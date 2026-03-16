"""
Groq API Client
===============
Replaces the old llm_client.py.
All AI calls (CV extraction + match explanation) go through here.

Install: pip install groq
Env var: GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxx
"""

import base64
import json
import logging
import os
import re
from typing import Optional

from groq import Groq

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------
TEXT_MODEL  = "llama-3.3-70b-versatile"   # Best quality for text extraction
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"  # For image-based CVs
FAST_MODEL  = "llama-3.1-8b-instant"       # Fast, for match explanations


def _get_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment variables.")
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# CV Extraction — Text
# ---------------------------------------------------------------------------

CV_EXTRACTION_PROMPT = """\
You are an expert CV/Resume parser.
Extract ALL information from the CV text and return ONLY a valid JSON object.
No markdown, no code fences, no explanation — just raw JSON.

JSON Schema:
{
  "name": "string | null",
  "email": "string | null",
  "phone": "string | null",
  "linkedin": "string | null",
  "github": "string | null",
  "education": [
    {"institution": "string|null", "degree": "string|null",
     "start_date": "string|null", "end_date": "string|null", "details": "string|null"}
  ],
  "experience": [
    {"company": "string|null", "role": "string|null",
     "start_date": "string|null", "end_date": "string|null", "details": "string|null"}
  ],
  "skills": ["skill1", "skill2"],
  "additional_sections": [
    {"section_name": "string", "items": ["item1"]}
  ],
  "confidence_score": 0.85
}

Rules:
- Use null for missing fields, never empty string
- Extract EVERY skill mentioned anywhere
- confidence_score: 0.0-1.0 based on completeness
"""


def extract_structured_cv(cv_text: str) -> str:
    """
    Send CV text to Groq and return a JSON string of extracted data.
    This is the direct replacement for the old llm_client.extract_structured_cv().
    """
    client = _get_client()

    response = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {"role": "system", "content": CV_EXTRACTION_PROMPT},
            {"role": "user", "content": f"CV TEXT:\n{cv_text}"},
        ],
        temperature=0.1,
        max_tokens=4096,
    )

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\s*```$", "", raw, flags=re.MULTILINE)
    raw = raw.strip()

    # Validate JSON before returning
    json.loads(raw)
    return raw


# ---------------------------------------------------------------------------
# CV Extraction — Vision (for image-based / Canva / scanned PDFs)
# ---------------------------------------------------------------------------

def extract_structured_cv_vision(page_images_b64: list) -> str:
    """
    Extract CV data from page images using Groq Vision model.
    Used when PDF has no extractable text (Canva, scanned, picture CVs).

    Args:
        page_images_b64: List of base64-encoded PNG page images

    Returns:
        JSON string of extracted CV data
    """
    client = _get_client()

    content = [
        {
            "type": "text",
            "text": (
                "This is a CV/Resume as an image. "
                "Extract ALL information and return ONLY valid JSON.\n\n"
                "JSON Schema:\n"
                '{"name":null,"email":null,"phone":null,"linkedin":null,"github":null,'
                '"education":[{"institution":null,"degree":null,"start_date":null,"end_date":null,"details":null}],'
                '"experience":[{"company":null,"role":null,"start_date":null,"end_date":null,"details":null}],'
                '"skills":[],'
                '"additional_sections":[{"section_name":"","items":[]}],'
                '"confidence_score":0.85}\n\n'
                "Rules:\n"
                "- Return ONLY JSON, no markdown, no explanation\n"
                "- Use null for missing fields\n"
                "- Extract EVERY skill, tool, technology mentioned\n"
                "- Read carefully, including decorative or stylized text"
            ),
        }
    ]

    # Add up to 3 pages as images
    for img_b64 in page_images_b64[:3]:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
        })

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0.1,
        max_tokens=4096,
    )

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\s*```$", "", raw, flags=re.MULTILINE)
    raw = raw.strip()

    json.loads(raw)  # Validate
    return raw


# ---------------------------------------------------------------------------
# Match Explanation — replaces llm_client.call_with_json_response()
# ---------------------------------------------------------------------------

MATCH_PROMPT_TEMPLATE = """\
You are an expert AI recruitment assistant. Analyze the compatibility between this candidate and job opportunity.

CANDIDATE PROFILE:
{candidate_profile}

JOB DESCRIPTION:
{job_description}

Evaluate:
1. Skills Relevance: Do the candidate's skills match job requirements? Transferable skills?
2. Experience Depth: Is the experience level appropriate?
3. Career Trajectory: Does this role align with career progression?
4. Cultural Fit: Based on available information.

Score from 0 to 100:
- 90-100: Exceptional match
- 75-89: Strong match
- 60-74: Good match
- 40-59: Moderate match
- 0-39: Poor match

Return ONLY valid JSON:
{{
  "score": <number 0-100>,
  "reasoning": "<2-3 sentence explanation>"
}}
"""


def call_with_json_response(prompt: str) -> str:
    """
    Direct replacement for llm_client.call_with_json_response().
    Used by matching_service.py for AI semantic scoring.
    """
    client = _get_client()

    response = client.chat.completions.create(
        model=FAST_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a recruitment assistant. Return ONLY valid JSON, no markdown.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=512,
    )

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\s*```$", "", raw, flags=re.MULTILINE)
    return raw.strip()


# ---------------------------------------------------------------------------
# Backward-compatible wrapper class
# (matching_service.py uses llm_client.call_with_json_response)
# ---------------------------------------------------------------------------

class _GroqClientWrapper:
    """Drop-in replacement for the old llm_client object."""

    def call_with_json_response(self, prompt: str) -> str:
        return call_with_json_response(prompt)


# Module-level singleton — same interface as old llm_client
llm_client = _GroqClientWrapper()
