"""
Semantic Section Classifier — Simplified (Regex-Based)
-------------------------------------------------------
Old version used sentence-transformers + sklearn.
New version uses fast regex keyword matching — Groq handles the heavy lifting.
Same public API, nothing else breaks.
"""

import re
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

SECTION_KEYWORDS: Dict[str, list] = {
    "experience": [
        "experience", "employment", "work history", "career", "professional",
        "job", "position", "responsibilities", "industrial exposure",
        "career history", "career snapshot", "professional journey",
    ],
    "education": [
        "education", "academic", "qualification", "degree", "university",
        "college", "school", "institute", "studies", "scholastic",
        "training", "hsc", "ssc", "bsc", "msc", "mba", "bba",
    ],
    "skills": [
        "skill", "competenc", "tech stack", "expertise", "proficienc",
        "tools", "technologies", "programming", "language", "framework",
        "software", "platform",
    ],
    "projects": [
        "project", "portfolio", "personal work", "open source",
    ],
    "certifications": [
        "certification", "certificate", "certified", "license",
        "credential", "award", "achievement",
    ],
}

HEADING_PATTERN = re.compile(
    r"^(?:[A-Z][A-Z\s&/\-]{2,40}|[A-Z][a-z][\w\s&/\-]{2,40})\s*$"
)


class SemanticSectionClassifier:
    """
    Lightweight section classifier using keyword matching.
    Groq handles nuanced extraction within each section.
    """

    def classify_heading(self, text: str) -> Optional[str]:
        lower = text.lower().strip()
        for section, keywords in SECTION_KEYWORDS.items():
            for kw in keywords:
                if kw in lower:
                    return section
        return None

    def segment_cv(self, text: str) -> Dict[str, str]:
        """
        Split CV into sections by detecting headings.
        Returns dict: section_name → section_text.
        Falls back to {'raw': text} if no clear sections found.
        """
        lines = text.split("\n")
        sections: Dict[str, list] = {}
        current_section = "other"
        buffer: list = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                buffer.append(line)
                continue

            is_short = len(stripped) <= 60
            is_heading = bool(HEADING_PATTERN.match(stripped)) or stripped.isupper()

            if is_short and is_heading:
                detected = self.classify_heading(stripped)
                if detected:
                    if buffer:
                        sections.setdefault(current_section, []).extend(buffer)
                        buffer = []
                    current_section = detected
                    continue

            buffer.append(line)

        if buffer:
            sections.setdefault(current_section, []).extend(buffer)

        result = {
            k: "\n".join(v).strip()
            for k, v in sections.items()
            if any(l.strip() for l in v)
        }

        if not result or (len(result) == 1 and "other" in result):
            logger.debug("No clear sections detected — returning full text as raw")
            return {"raw": text}

        logger.info(f"Sections detected: {list(result.keys())}")
        return result

    def classify_paragraph(self, text: str) -> Optional[str]:
        return self.classify_heading(text)


# Module-level singleton — same interface as before
semantic_classifier = SemanticSectionClassifier()
