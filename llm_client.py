import json
import re
import base64
from typing import Any, Dict, Optional

from app.core.config import get_settings
from app.utils.helpers import LLMAPIError, get_logger

logger = get_logger(__name__)


class LLMClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.groq_api_key          # ← .env এ GROQ_API_KEY
        self.model_name = "llama-3.3-70b-versatile"   # Text model
        self.vision_model = "meta-llama/llama-4-scout-17b-16e-instruct"  # Vision model

        key = self.api_key
        masked_key = f"{key[:6]}...{key[-4:]}" if key and len(key) > 10 else "None/Too Short"
        logger.info(f"Initializing LLMClient with Groq Key: {masked_key}, Model: {self.model_name}")

    def _get_client(self):
        try:
            from groq import Groq
        except ImportError:
            raise LLMAPIError("groq package not installed. Run: pip install groq")
        if not self.api_key:
            raise LLMAPIError("GROQ_API_KEY is not set in environment variables.")
        return Groq(api_key=self.api_key)

    def _clean_json_response(self, text: str) -> str:
        """Sanitize LLM output to extract pure JSON content."""
        text = text.strip()

        # Remove markdown fences
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2:
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                text = "\n".join(lines).strip()

        # Fallback: extract anything between first { and last }
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            text = text[start: end + 1]

        return text

    def _build_prompt(self, cv_text: str) -> str:
        prompt = (
            "Extract ALL structured information from the following CV text.\n"
            "NOTE: This text might be a CHUNK of a larger CV, so it may not contain all fields.\n"
            "Return ONLY valid JSON. No explanations. No extra text.\n"
            "If a field is missing in this specific text, return null for strings or an empty array [] for lists.\n\n"
            "🧠 SEMANTIC SECTION DETECTION:\n"
            "Do not trust headings blindly. Map unconventional headings to standard fields based on content:\n"
            "- 'Experience' = Professional Journey, Career Snapshot, Employment History, Industrial Exposure, Career History, Work Experience.\n"
            "- 'Education' = Academic Background, Qualifications, Scholastic History, Formal Training.\n"
            "- 'Skills' = Tech Stack, Core Competencies, Expertise, Professional Proficiencies.\n"
            "- If a section doesn't have a clear heading, infer its type from the content (e.g., list of companies = experience).\n\n"
            "1. Extract core fields:\n"
            "   - name (string|null)\n"
            "   - email (string|null)\n"
            "   - phone (string|null)\n"
            "   - linkedin (string|null)\n"
            "   - github (string|null)\n"
            "   - education (array of objects: institution, degree, start_date (YYYY-MM), end_date (YYYY-MM), details)\n"
            "   - experience (array of objects: company, role, start_date (YYYY-MM), end_date (YYYY-MM), details)\n"
            "   - skills (array of strings)\n\n"
            "🚨 EXPERIENCE & DATE RULES:\n"
            "- ALWAYS detect and extract date ranges for experience and education.\n"
            "- If dates appear on same line as role/company, separate them properly.\n"
            "- If end date is missing, assume 'Present'.\n"
            "- Detect bullet points under each job as 'details'.\n"
            "- Dates should be in YYYY-MM format if possible, or just YYYY.\n\n"
            "🚨 EDUCATION RULES (STRICT):\n"
            "- You MUST extract all education entries.\n"
            "- Identify: degree, institution, start_year, end_year, and grade (if available).\n"
            "- NEVER ignore partial entries. If only a degree or institution is found, return it.\n"
            "- If a year range (e.g., 2018–2022) is found, split it correctly.\n"
            "- Return an empty list only if absolutely no education exists.\n\n"
            "2. Extract ANY other sections present in the CV (e.g., Awards, Certifications, Projects, Publications, Languages, etc.).\n"
            "   Put them inside an array called 'additional_sections'.\n\n"
            "Use this exact schema structure:\n"
            "{\n"
            '  "name": string|null,\n'
            '  "email": string|null,\n'
            '  "phone": string|null,\n'
            '  "linkedin": string|null,\n'
            '  "github": string|null,\n'
            '  "education": [{"institution": string, "degree": string, "start_date": string, "end_date": string, "details": string}],\n'
            '  "experience": [{"company": string, "role": string, "start_date": string, "end_date": string, "details": string}],\n'
            '  "skills": [string],\n'
            '  "additional_sections": [\n'
            '    {\n'
            '      "section_name": "...",\n'
            '      "items": [string]\n'
            '    }\n'
            '  ],\n'
            '  "confidence_score": float (0.0 to 1.0 representing your confidence in this extraction)\n'
            "}\n\n"
            "CV TEXT:\n"
            f'"""{cv_text}"""'
        )
        return prompt

    def extract_structured_cv(self, cv_text: str) -> str:
        """
        Extract structured CV data from plain text.
        Drop-in replacement for old OpenRouter-based extraction.
        """
        client = self._get_client()
        prompt = self._build_prompt(cv_text)

        try:
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict JSON extraction engine. "
                            "Return ONLY valid JSON. No markdown. No code fences. "
                            "No explanations. No commentary. No extra text."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=4096,
            )

            raw_text = response.choices[0].message.content
            logger.debug(f"RAW LLM OUTPUT: {raw_text}")
            return self._clean_json_response(raw_text)

        except Exception as exc:
            logger.error(f"Groq extract_structured_cv failed: {exc}")
            raise LLMAPIError(f"Groq API call failed: {str(exc)}")

    def extract_structured_cv_vision(self, page_images_b64: list) -> str:
        """
        Extract CV data from page images using Groq Vision.
        Used for image-based PDFs (Canva, scanned, picture CVs).

        Args:
            page_images_b64: List of base64-encoded PNG page images

        Returns:
            Cleaned JSON string
        """
        client = self._get_client()

        content = [
            {
                "type": "text",
                "text": (
                    "You are an expert CV parser. Read this CV image VERY carefully.\n"
                    "Extract EVERY piece of text you can see, including decorative or stylized fonts.\n"
                    "Return ONLY valid JSON, no markdown, no explanation:\n\n"
                    "{\n"
                    '  "name": string|null,\n'
                    '  "email": string|null,\n'
                    '  "phone": string|null,\n'
                    '  "linkedin": string|null,\n'
                    '  "github": string|null,\n'
                    '  "education": [{"institution": string, "degree": string, "start_date": string, "end_date": string, "details": string}],\n'
                    '  "experience": [{"company": string, "role": string, "start_date": string, "end_date": string, "details": string}],\n'
                    '  "skills": [string],\n'
                    '  "additional_sections": [{"section_name": string, "items": [string]}],\n'
                    '  "confidence_score": float (0.0 to 1.0, NEVER null, use 0.5 if unsure)\n'
                    "}\n\n"
                    "IMPORTANT:\n"
                    "- confidence_score MUST be a float, never null\n"
                    "- Read ALL text in the image including headers, sidebars, footers\n"
                    "- Extract skills from every section, not just the skills section\n"
                    "- If end date is missing, use 'Present'"
                ),
            }
        ]

        # Add up to 3 pages with high detail
        for img_b64 in page_images_b64[:3]:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{img_b64}",
                    "detail": "high",
                },
            })

        try:
            response = client.chat.completions.create(
                model=self.vision_model,
                messages=[{"role": "user", "content": content}],
                temperature=0.1,
                max_tokens=4096,
            )

            raw_text = response.choices[0].message.content
            logger.debug(f"RAW VISION OUTPUT: {raw_text}")
            return self._clean_json_response(raw_text)

        except Exception as exc:
            logger.error(f"Groq vision extraction failed: {exc}")
            raise LLMAPIError(f"Groq Vision API call failed: {str(exc)}")

    def call_with_json_response(self, prompt: str) -> str:
        """
        Call Groq with a custom prompt and expect JSON response.
        Drop-in replacement for old OpenRouter call_with_json_response().
        Used by matching_service.py for AI semantic scoring.
        """
        client = self._get_client()

        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",  # Fast model for match scoring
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

            raw_text = response.choices[0].message.content
            logger.debug(f"RAW LLM OUTPUT: {raw_text}")
            return self._clean_json_response(raw_text)

        except Exception as exc:
            logger.error(f"Groq call_with_json_response failed: {exc}")
            raise LLMAPIError(f"Groq API call failed: {str(exc)}")


# Module-level singleton — same interface as before
llm_client = LLMClient()


def extract_structured_cv(cv_text: str) -> str:
    """Module-level function — same as before, used by extractor.py"""
    return llm_client.extract_structured_cv(cv_text)
