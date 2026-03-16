"""
AI Job Matching Engine - Multi-Layer Scoring Algorithm

Layers:
1. Skill Score      (50%) - Rule-based skill matching
2. Experience Score (20%) - Experience requirement validation
3. Education Score  (10%) - Education level comparison
4. AI Semantic Score(20%) - Groq-powered semantic analysis (replaces old LLM)
"""

import json
from typing import Dict, List, Optional, Tuple

# ✅ Updated: import from groq_client instead of old llm_client
from app.core.groq_client import llm_client
from app.utils.helpers import get_logger

logger = get_logger(__name__)


# ============================================================================
# Layer 1: Skill Scoring (Rule-Based)
# ============================================================================

def calculate_skill_score(candidate_skills: List[str], job_skills: List[str]) -> float:
    if not job_skills:
        return 100.0

    candidate_set = set(s.lower().strip() for s in candidate_skills if s)
    job_set = set(s.lower().strip() for s in job_skills if s)

    if not job_set:
        return 100.0

    matched = candidate_set & job_set
    score = (len(matched) / len(job_set)) * 100
    return round(score, 2)


def get_matched_skills(candidate_skills: List[str], job_skills: List[str]) -> List[str]:
    candidate_set = set(s.lower().strip() for s in candidate_skills if s)
    job_set = set(s.lower().strip() for s in job_skills if s)
    return list(candidate_set & job_set)


def get_missing_skills(candidate_skills: List[str], job_skills: List[str]) -> List[str]:
    candidate_set = set(s.lower().strip() for s in candidate_skills if s)
    job_set = set(s.lower().strip() for s in job_skills if s)
    return list(job_set - candidate_set)


# ============================================================================
# Layer 2: Experience Scoring
# ============================================================================

def calculate_experience_score(
    candidate_years: Optional[float],
    job_min_years: Optional[float],
    job_max_years: Optional[float] = None,
) -> float:
    if not job_min_years or job_min_years <= 0:
        return 100.0

    if not candidate_years or candidate_years < 0:
        return 0.0

    if candidate_years >= job_min_years:
        if job_max_years and candidate_years > job_max_years:
            overqualification = candidate_years - job_max_years
            penalty = min(30, overqualification * 5)
            return max(70, 100 - penalty)
        return 100.0

    score = (candidate_years / job_min_years) * 100
    return round(score, 2)


# ============================================================================
# Layer 3: Education Scoring
# ============================================================================

EDUCATION_HIERARCHY = {
    'phd': 4, 'doctorate': 4, 'dr.': 4, 'dphil': 4,
    'masters': 3, 'ms': 3, 'ma': 3, 'mba': 3, 'm.eng': 3, 'mphil': 3,
    'master': 3, 'postgraduate': 3,
    'bachelor': 2, 'bs': 2, 'ba': 2, 'beng': 2, 'b.tech': 2, 'be': 2,
    'b.sc': 2, 'b.a': 2, 'undergraduate': 2, 'degree': 2,
    'diploma': 1, 'hsc': 1, 'high school': 1, 'ssc': 1,
    'certificate': 1, 'certification': 1,
}


def extract_education_level(education_text: Optional[str]) -> int:
    if not education_text:
        return 0
    text_lower = education_text.lower()
    for keyword, level in sorted(EDUCATION_HIERARCHY.items(), key=lambda x: x[1], reverse=True):
        if keyword in text_lower:
            return level
    return 0


def calculate_education_score(
    candidate_education: Optional[str],
    job_education_required: Optional[str],
) -> float:
    if not job_education_required:
        return 100.0

    cand_level = extract_education_level(candidate_education)
    job_level = extract_education_level(job_education_required)

    if job_level == 0:
        return 100.0

    if cand_level >= job_level:
        return 100.0

    if cand_level > 0:
        return (cand_level / job_level) * 100

    return 0.0


# ============================================================================
# Layer 4: AI Semantic Scoring (Groq)
# ============================================================================

def build_candidate_summary(
    profile: Dict,
    skills: List[str],
    education_data: List[Dict],
    experience_data: List[Dict],
) -> Dict:
    highest_degree = None
    if education_data:
        sorted_edu = sorted(
            education_data,
            key=lambda x: extract_education_level(x.get("degree", "")),
            reverse=True,
        )
        highest_degree = sorted_edu[0].get("degree") if sorted_edu else None

    return {
        "name": profile.get("full_name", "Anonymous"),
        "email": profile.get("email", ""),
        "total_experience_years": profile.get("total_experience_years", 0),
        "skills": skills,
        "highest_degree": highest_degree,
        "recent_experience": experience_data[:2] if experience_data else [],
        "headline": (
            f"{profile.get('full_name', 'Candidate')} - "
            f"{len(skills)} skills, "
            f"{profile.get('total_experience_years', 0)} years experience"
        ),
    }


def build_job_summary(job: Dict, required_skills: List[str]) -> Dict:
    return {
        "title": job.get("title", "Unknown Position"),
        "company": job.get("company", "Confidential"),
        "location": job.get("location", "Not specified"),
        "work_mode": job.get("work_mode", "Not specified"),
        "required_skills": required_skills,
        "min_experience_years": job.get("min_experience_years"),
        "max_experience_years": job.get("max_experience_years"),
        "education_required": job.get("education_required"),
        "description": (job.get("description", "")[:500] if job.get("description") else ""),
        "salary_range": (
            f"{job.get('salary_min','')}-{job.get('salary_max','')} {job.get('currency','')}"
            if job.get("salary_min")
            else "Not disclosed"
        ),
    }


AI_MATCH_PROMPT_TEMPLATE = """You are an expert AI recruitment assistant. Analyze the compatibility between this candidate and job opportunity.

CANDIDATE PROFILE:
{candidate_profile}

JOB DESCRIPTION:
{job_description}

Evaluate:
1. Skills Relevance: Do the candidate's skills match job requirements? Transferable skills?
2. Experience Depth: Is experience level appropriate?
3. Career Trajectory: Does this role align with career progression?
4. Cultural Fit: Based on available information.

Score 0-100:
- 90-100: Exceptional match
- 75-89:  Strong match
- 60-74:  Good match
- 40-59:  Moderate match
- 0-39:   Poor match

Return ONLY valid JSON:
{{
  "score": <number 0-100>,
  "reasoning": "<2-3 sentence explanation>"
}}
"""


def calculate_ai_semantic_score(
    candidate_profile: Dict,
    job_description: Dict,
) -> Tuple[float, str]:
    """
    Use Groq to assess semantic similarity between candidate and job.
    Replacement for old OpenRouter/LLM based scoring.
    """
    try:
        prompt = AI_MATCH_PROMPT_TEMPLATE.format(
            candidate_profile=json.dumps(candidate_profile, indent=2, default=str),
            job_description=json.dumps(job_description, indent=2, default=str),
        )

        response_text = llm_client.call_with_json_response(prompt)

        result = json.loads(response_text)
        score = float(result.get("score", 50))
        reasoning = result.get("reasoning", "AI assessment unavailable")

        if not (0 <= score <= 100):
            logger.warning(f"AI score out of range: {score}, clamping")
            score = max(0, min(100, score))

        return score, reasoning

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse AI response JSON: {e}")
        return 50.0, "AI analysis encountered an error"
    except Exception as e:
        logger.error(f"AI semantic scoring failed: {e}")
        return 50.0, "AI scoring unavailable"


# ============================================================================
# Final Score Calculation
# ============================================================================

DEFAULT_WEIGHTS = {
    "skill":       0.50,
    "experience":  0.20,
    "education":   0.10,
    "ai_semantic": 0.20,
}


def calculate_final_match_score(
    skill_score: float,
    experience_score: float,
    education_score: float,
    ai_score: float,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    if weights is None:
        weights = DEFAULT_WEIGHTS

    total_weight = sum(weights.values())
    if abs(total_weight - 1.0) > 0.01:
        logger.warning(f"Weights sum to {total_weight}, normalizing")
        weights = {k: v / total_weight for k, v in weights.items()}

    final_score = (
        skill_score       * weights["skill"] +
        experience_score  * weights["experience"] +
        education_score   * weights["education"] +
        ai_score          * weights["ai_semantic"]
    )
    return round(final_score, 2)


# ============================================================================
# Utility Functions  (unchanged)
# ============================================================================

def get_match_grade(score: float) -> str:
    if score >= 90: return "A+"
    elif score >= 85: return "A"
    elif score >= 80: return "A-"
    elif score >= 75: return "B+"
    elif score >= 70: return "B"
    elif score >= 65: return "B-"
    elif score >= 60: return "C+"
    elif score >= 55: return "C"
    elif score >= 50: return "C-"
    elif score >= 40: return "D"
    else: return "F"


def get_match_label(score: float) -> str:
    if score >= 90: return "Exceptional Match"
    elif score >= 80: return "Excellent Match"
    elif score >= 70: return "Strong Match"
    elif score >= 60: return "Good Match"
    elif score >= 50: return "Moderate Match"
    elif score >= 40: return "Weak Match"
    else: return "Poor Match"


def format_match_report(
    final_score: float,
    skill_score: float,
    experience_score: float,
    education_score: float,
    ai_score: float,
    ai_reasoning: str,
    matched_skills: List[str],
    missing_skills: List[str],
) -> str:
    grade = get_match_grade(final_score)
    label = get_match_label(final_score)

    return f"""
MATCH ANALYSIS REPORT
{'='*50}
Overall Score: {final_score:.1f}% ({grade} - {label})
{'='*50}

SCORE BREAKDOWN:
├─ Skill Match:   {skill_score:5.1f}% / 50% weight
├─ Experience:    {experience_score:5.1f}% / 20% weight
├─ Education:     {education_score:5.1f}% / 10% weight
└─ AI Assessment: {ai_score:5.1f}% / 20% weight

SKILLS ANALYSIS:
✓ Matched: {', '.join(matched_skills) if matched_skills else 'None identified'}
✗ Missing: {', '.join(missing_skills) if missing_skills else 'All requirements met'}

AI INSIGHT:
{ai_reasoning}

{'='*50}
"""
