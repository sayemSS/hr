"""
CV Data Extractor
-----------------
Full pipeline:
  1. Clean raw text
  2. Regex pre-extraction (email / phone / links)
  3. Semantic segmentation (section-aware)
  4. Groq-powered structured extraction per section
     → For image-based PDFs (Canva/scanned): Groq Vision OCR
  5. Map-reduce merge of multi-chunk results
  6. Post-merge regex fallbacks
"""

import json
import re
from typing import Any, Dict, List, Optional

# ✅ Updated: now uses Groq instead of old LLM client
from app.core.groq_client import extract_structured_cv as llm_extract_structured_cv
from app.core.groq_client import extract_structured_cv_vision
from app.candidate.schemas.cv_schema import CVExtractedData
from app.candidate.services.semantic_service import semantic_classifier
from app.candidate.services.text_cleaner import clean_text
from app.candidate.services.file_parser import is_image_based_pdf
from app.utils.date_norm import normalize_date
from app.utils.helpers import ExtractionError, get_logger

logger = get_logger(__name__)

MAX_CHUNK_SIZE = 6000  # ~1500-2000 tokens


# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

def extract_basic_fields(text: str) -> Dict[str, Optional[str]]:
    """Extract email, phone, linkedin, github via regex (fast, reliable)."""
    results = {"email": None, "phone": None, "linkedin": None, "github": None}

    email_match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    if email_match:
        results["email"] = email_match.group()

    phone_match = re.search(r"(\+?\d[\d\s\-\(\)]{7,}\d)", text)
    if phone_match:
        results["phone"] = phone_match.group()

    linkedin_match = re.search(r"linkedin\.com/in/[a-zA-Z0-9_-]+", text)
    if linkedin_match:
        results["linkedin"] = f"https://{linkedin_match.group()}"

    github_match = re.search(r"github\.com/[a-zA-Z0-9_-]+", text)
    if github_match:
        match = github_match.group()
        if not any(x in match for x in ["/features", "/pulls", "/issues"]):
            results["github"] = f"https://{match}"

    return results


def extract_degree_fallback(text: str) -> List[Dict[str, Any]]:
    """Fallback: detect degrees via regex if Groq missed them."""
    degrees = []
    degree_pattern = r"(B\.?Sc|M\.?Sc|Bachelor|Master|PhD|BBA|MBA|HSC|SSC|Diploma|Engineering|B\.E\.)"
    lines = text.split("\n")
    for i, line in enumerate(lines):
        match = re.search(degree_pattern, line, re.IGNORECASE)
        if match:
            context = "\n".join(lines[i: min(i + 3, len(lines))])
            degrees.append(
                {
                    "degree": match.group(),
                    "details": context.strip(),
                    "institution": None,
                    "start_date": None,
                    "end_date": None,
                }
            )
    return degrees


def _recover_missing_dates(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Try to recover start/end dates from 'details' via regex."""
    if entry.get("start_date") and entry.get("end_date"):
        return entry

    details = entry.get("details", "")
    if not details:
        return entry

    months = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
    date_part = rf"({months}\s?\d{{4}}|\d{{1,2}}/\d{{2,4}}|\d{{4}})"
    range_pattern = rf"{date_part}\s?[-–—to ]+\s?({date_part}|Present|Current|Now)"

    match = re.search(range_pattern, details, re.IGNORECASE)
    if match:
        if not entry.get("start_date"):
            entry["start_date"] = normalize_date(match.group(1))
        if not entry.get("end_date"):
            entry["end_date"] = normalize_date(match.group(3))

    return entry


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk_text(text: str, max_size: int = MAX_CHUNK_SIZE) -> List[str]:
    """Split text into chunks at logical boundaries."""
    if len(text) <= max_size:
        return [text]

    chunks = []
    current_text = text

    while current_text:
        if len(current_text) <= max_size:
            chunks.append(current_text)
            break

        split_point = current_text.rfind("\n\n", 0, max_size)
        if split_point == -1 or split_point < max_size * 0.5:
            split_point = current_text.rfind("\n", 0, max_size)
        if split_point == -1 or split_point < max_size * 0.5:
            split_point = current_text.rfind(". ", 0, max_size)
        if split_point == -1 or split_point < max_size * 0.5:
            split_point = current_text.rfind(" ", 0, max_size)
        if split_point == -1:
            split_point = max_size

        chunks.append(current_text[:split_point].strip())
        current_text = current_text[split_point:].strip()

    logger.info(f"Split large CV into {len(chunks)} chunks")
    return chunks


# ---------------------------------------------------------------------------
# Merge (Map-Reduce)
# ---------------------------------------------------------------------------

def _merge_cv_results(results: List[CVExtractedData]) -> CVExtractedData:
    """Merge multiple extraction results into one."""
    if not results:
        return CVExtractedData()
    if len(results) == 1:
        return results[0]

    merged = CVExtractedData()
    scores = []

    for res in results:
        if not merged.name and res.name:
            merged.name = res.name
        if not merged.email and res.email:
            merged.email = res.email
        if not merged.phone and res.phone:
            merged.phone = res.phone
        if not merged.linkedin and res.linkedin:
            merged.linkedin = res.linkedin
        if not merged.github and res.github:
            merged.github = res.github

        # Education — deduplicate
        for res_edu in res.education:
            found = False
            for m_edu in merged.education:
                if (
                    m_edu.institution and res_edu.institution
                    and m_edu.institution.lower() == res_edu.institution.lower()
                ) or (
                    m_edu.degree and res_edu.degree
                    and m_edu.degree.lower() == res_edu.degree.lower()
                ):
                    if not m_edu.institution: m_edu.institution = res_edu.institution
                    if not m_edu.degree:       m_edu.degree = res_edu.degree
                    if not m_edu.start_date:   m_edu.start_date = res_edu.start_date
                    if not m_edu.end_date:     m_edu.end_date = res_edu.end_date
                    if not m_edu.details:      m_edu.details = res_edu.details
                    found = True
                    break
            if not found:
                merged.education.append(res_edu)

        merged.experience.extend(res.experience)

        # Skills — deduplicate
        for skill in res.skills:
            if skill.lower() not in [s.lower() for s in merged.skills]:
                merged.skills.append(skill)

        # Additional sections
        for new_sec in res.additional_sections:
            found = False
            for ex_sec in merged.additional_sections:
                if ex_sec.section_name.lower() == new_sec.section_name.lower():
                    ex_sec.items.extend(new_sec.items)
                    found = True
                    break
            if not found:
                merged.additional_sections.append(new_sec)

        scores.append(res.confidence_score)

    if scores:
        merged.confidence_score = sum(scores) / len(scores)

    return merged


# ---------------------------------------------------------------------------
# JSON normalisation
# ---------------------------------------------------------------------------

def _normalize_cv_json(data: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure Groq JSON matches expected schema structure."""
    required_keys = [
        "name", "email", "phone", "linkedin", "github",
        "education", "experience", "skills",
        "additional_sections", "confidence_score",
    ]
    for key in required_keys:
        if key not in data:
            if key in ("name", "email", "phone", "linkedin", "github"):
                data[key] = None
            elif key == "confidence_score":
                data[key] = 0.0
            else:
                data[key] = []

    try:
        data["confidence_score"] = float(data.get("confidence_score", 0.0))
    except (ValueError, TypeError):
        data["confidence_score"] = 0.0

    for key in ("education", "experience", "skills", "additional_sections"):
        if not isinstance(data.get(key), list):
            data[key] = []

    # Normalise education
    fixed_education = []
    for item in data.get("education", []):
        if isinstance(item, dict):
            item = _recover_missing_dates(item)
            fixed_education.append({
                "institution": str(item["institution"]) if item.get("institution") else None,
                "degree":      str(item["degree"])      if item.get("degree")      else None,
                "start_date":  normalize_date(str(item["start_date"])) if item.get("start_date") else None,
                "end_date":    normalize_date(str(item["end_date"]))   if item.get("end_date")   else None,
                "details":     str(item["details"])     if item.get("details")     else None,
            })
        elif isinstance(item, str):
            fixed_education.append({"institution": item})
    data["education"] = fixed_education

    # Normalise experience
    fixed_experience = []
    for item in data.get("experience", []):
        if isinstance(item, dict):
            item = _recover_missing_dates(item)
            fixed_experience.append({
                "company":    str(item["company"])    if item.get("company")    else None,
                "role":       str(item["role"])       if item.get("role")       else None,
                "start_date": normalize_date(str(item["start_date"])) if item.get("start_date") else None,
                "end_date":   normalize_date(str(item["end_date"]))   if item.get("end_date")   else None,
                "details":    str(item["details"])    if item.get("details")    else None,
            })
        elif isinstance(item, str):
            fixed_experience.append({"company": item})
    data["experience"] = fixed_experience

    # Normalise additional sections
    fixed_additional = []
    for section in data.get("additional_sections", []):
        if isinstance(section, dict):
            section_name = str(section.get("section_name", "Unknown"))
            items_raw = section.get("items", [])
            items = (
                [str(i) for i in items_raw if i is not None]
                if isinstance(items_raw, list)
                else ([str(items_raw)] if items_raw else [])
            )
            fixed_additional.append({"section_name": section_name, "items": items})
        elif isinstance(section, str):
            fixed_additional.append({"section_name": section, "items": []})
    data["additional_sections"] = fixed_additional

    return data


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def extract_cv_data(raw_text: str, page_images_b64: list = None) -> CVExtractedData:
    """
    Full extraction pipeline.

    Args:
        raw_text:        Plain text extracted from the file (may be empty for image PDFs)
        page_images_b64: Base64 PNG images per page (used when raw_text is too short)

    Returns:
        CVExtractedData
    """
    cleaned_text = clean_text(raw_text)

    # -----------------------------------------------------------------------
    # Path A: Image-based PDF (Canva, scanned) → Groq Vision
    # -----------------------------------------------------------------------
    if is_image_based_pdf(cleaned_text) and page_images_b64:
        logger.info("Image-based PDF detected — using Groq Vision OCR")
        try:
            llm_response = extract_structured_cv_vision(page_images_b64)
            data = json.loads(llm_response)
            normalized = _normalize_cv_json(data)
            result = CVExtractedData.model_validate(normalized)
            logger.info("Vision extraction successful")
            return result
        except Exception as exc:
            logger.error(f"Vision extraction failed: {exc} — falling back to text pipeline")

    # -----------------------------------------------------------------------
    # Path B: Text-based PDF / DOCX → Groq text model
    # -----------------------------------------------------------------------

    # Step 1 — Regex pre-extraction
    basic_info = extract_basic_fields(cleaned_text)
    logger.info(f"Regex pre-extraction: {basic_info}")

    # Step 2 — Semantic segmentation
    segmented_data = semantic_classifier.segment_cv(cleaned_text)

    extraction_results = []

    # Step 3 — Groq extraction per section
    for section_name, section_content in segmented_data.items():
        if not section_content.strip():
            continue

        logger.info(f"Processing section: {section_name}")
        max_size = MAX_CHUNK_SIZE * 2 if section_name == "education" else MAX_CHUNK_SIZE
        chunks = _chunk_text(section_content, max_size=max_size)

        for i, chunk in enumerate(chunks):
            context_chunk = f"--- SECTION: {section_name.upper()} ---\n{chunk}"
            try:
                llm_response = llm_extract_structured_cv(context_chunk)
                data = json.loads(llm_response)
                normalized = _normalize_cv_json(data)
                validated = CVExtractedData.model_validate(normalized)
                extraction_results.append(validated)
            except Exception as exc:
                logger.error(f"Extraction failed for {section_name} chunk {i+1}: {exc}")
                continue

    # Step 4 — Fallback: blind chunking
    if not extraction_results:
        logger.warning("Section-aware extraction returned nothing. Falling back to blind chunking.")
        for i, chunk in enumerate(_chunk_text(cleaned_text)):
            try:
                llm_response = llm_extract_structured_cv(chunk)
                data = json.loads(llm_response)
                normalized = _normalize_cv_json(data)
                validated = CVExtractedData.model_validate(normalized)
                extraction_results.append(validated)
            except Exception:
                continue

    if not extraction_results:
        raise ExtractionError("Failed to extract data from any part of the CV")

    # Step 5 — Merge
    final_data = _merge_cv_results(extraction_results)

    # Step 6 — Post-merge regex fallbacks
    if not final_data.email:    final_data.email    = basic_info["email"]
    if not final_data.phone:    final_data.phone    = basic_info["phone"]
    if not final_data.linkedin: final_data.linkedin = basic_info["linkedin"]
    if not final_data.github:   final_data.github   = basic_info["github"]

    # Step 7 — Education regex fallback
    if not final_data.education:
        logger.warning("No education found by Groq. Applying regex fallback.")
        for edu in extract_degree_fallback(cleaned_text):
            final_data.education.append(edu)

    logger.info(f"Extraction complete — merged {len(extraction_results)} passes")
    return final_data
