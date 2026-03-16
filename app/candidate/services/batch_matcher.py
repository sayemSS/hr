"""
Batch Job-Candidate Matching Processor

This module handles bulk matching operations:
- Match one candidate against all active jobs
- Match one job against all candidate profiles
- Scheduled batch recalculation of all matches

Optimized for performance with database connection pooling and error handling.
"""

import asyncio
from typing import Dict, List, Optional
from datetime import datetime

from app.core.database import db_manager
from app.candidate.services.matching_service import (
    calculate_skill_score,
    calculate_experience_score,
    calculate_education_score,
    calculate_ai_semantic_score,
    calculate_final_match_score,
    build_candidate_summary,
    build_job_summary,
    get_matched_skills,
    get_missing_skills,
    format_match_report,
)
from app.utils.helpers import get_logger

logger = get_logger(__name__)


# ============================================================================
# LOB Handling Utilities
# ============================================================================

def _read_lob_value(lob_obj):
    """
    Safely read Oracle LOB/CLOB object content.
    
    Args:
        lob_obj: Oracle LOB object or regular value
        
    Returns:
        String content if LOB, original value otherwise
    """
    if lob_obj is None:
        return None
    
    try:
        # Check if it's a LOB object with read() method
        if hasattr(lob_obj, 'read'):
            return lob_obj.read()
        # Otherwise return as-is
        return lob_obj
    except Exception:
        # If reading fails, convert to string
        return str(lob_obj) if lob_obj else None


# ============================================================================
# Database Helper Functions
# ============================================================================

def get_all_active_jobs() -> List[Dict]:
    """Fetch all active job postings."""
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT 
                id, title, company, description,
                min_experience_years, max_experience_years,
                education_required, location, work_mode,
                salary_min, salary_max, currency
            FROM job_postings
            WHERE status = 'open'
            ORDER BY created_at DESC
        """)
        
        columns = ['id', 'title', 'company', 'description',
                   'min_experience_years', 'max_experience_years',
                   'education_required', 'location', 'work_mode',
                   'salary_min', 'salary_max', 'currency']
        
        jobs = []
        for row in cursor.fetchall():
            # Handle CLOB columns (description may be a LOB)
            job_dict = {
                'id': row[0],
                'title': row[1],
                'company': row[2],
                'description': _read_lob_value(row[3]),  # Read CLOB properly
                'min_experience_years': row[4],
                'max_experience_years': row[5],
                'education_required': row[6],
                'location': row[7],
                'work_mode': row[8],
                'salary_min': row[9],
                'salary_max': row[10],
                'currency': row[11]
            }
            # Fetch required skills for this job
            cursor.execute("""
                SELECT skill_name FROM job_required_skills
                WHERE job_id = :job_id
            """, {'job_id': job_dict['id']})
            job_dict['skills'] = [r[0] for r in cursor.fetchall()]
            jobs.append(job_dict)
        
        return jobs
        
    finally:
        cursor.close()


def get_all_profiles() -> List[Dict]:
    """Fetch all candidate profiles."""
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT 
                id, user_id, full_name, email, phone,
                total_experience_years, confidence_score,
                structured_data
            FROM job_profiles
            ORDER BY created_at DESC
        """)
        
        columns = ['id', 'user_id', 'full_name', 'email', 'phone',
                   'total_experience_years', 'confidence_score', 'structured_data']
        
        profiles = []
        for row in cursor.fetchall():
            profile_dict = dict(zip(columns, row))
            profiles.append(profile_dict)
        
        return profiles
        
    finally:
        cursor.close()


def get_skills_for_profile(profile_id: int) -> List[str]:
    """Get all skills for a specific profile."""
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        # Get user_id from profile
        cursor.execute("""
            SELECT user_id FROM job_profiles WHERE id = :profile_id
        """, {'profile_id': profile_id})
        result = cursor.fetchone()
        
        if not result:
            return []
        
        user_id = result[0]
        
        # Get skills
        cursor.execute("""
            SELECT skill_name FROM job_skills
            WHERE user_id = :user_id
        """, {'user_id': user_id})
        
        return [r[0] for r in cursor.fetchall()]
        
    finally:
        cursor.close()


def get_education_for_profile(profile_id: int) -> List[Dict]:
    """Get education history for a profile."""
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT degree, institution, start_date, end_date, details
            FROM job_education
            WHERE user_id = (
                SELECT user_id FROM job_profiles WHERE id = :profile_id
            )
            ORDER BY 
                CASE 
                    WHEN end_date IS NULL OR end_date = '' THEN 1
                    ELSE 0
                END DESC,
                end_date DESC
        """, {'profile_id': profile_id})
        
        columns = ['degree', 'institution', 'start_date', 'end_date', 'details']
        education_rows = []
        for row in cursor.fetchall():
            education_rows.append({
                'degree': row[0],
                'institution': row[1],
                'start_date': row[2],
                'end_date': row[3],
                'details': _read_lob_value(row[4])  # Read CLOB properly
            })
        return education_rows
        
    finally:
        cursor.close()


def get_experience_for_profile(profile_id: int) -> List[Dict]:
    """Get work experience for a profile."""
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT company, role, start_date, end_date, description
            FROM job_experiences
            WHERE user_id = (
                SELECT user_id FROM job_profiles WHERE id = :profile_id
            )
            ORDER BY 
                CASE 
                    WHEN end_date IS NULL OR end_date = '' THEN 1
                    ELSE 0
                END DESC,
                end_date DESC
        """, {'profile_id': profile_id})
        
        columns = ['company', 'role', 'start_date', 'end_date', 'description']
        experience_rows = []
        for row in cursor.fetchall():
            experience_rows.append({
                'company': row[0],
                'role': row[1],
                'start_date': row[2],
                'end_date': row[3],
                'description': _read_lob_value(row[4])  # Read CLOB properly
            })
        return experience_rows
        
    finally:
        cursor.close()


def get_required_skills_for_job(job_id: int) -> List[str]:
    """Get required skills for a job."""
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT skill_name FROM job_required_skills
            WHERE job_id = :job_id
        """, {'job_id': job_id})
        
        return [r[0] for r in cursor.fetchall()]
        
    finally:
        cursor.close()


def get_responsibilities_for_job(job_id: int) -> List[str]:
    """Get responsibilities for a job."""
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        # Check if table exists first
        cursor.execute("SELECT COUNT(*) FROM user_tables WHERE table_name = 'JOB_RESPONSIBILITIES'")
        if cursor.fetchone()[0] > 0:
            cursor.execute("""
                SELECT responsibility FROM job_responsibilities
                WHERE job_id = :job_id
                ORDER BY id
            """, {'job_id': job_id})
            return [_read_lob_value(r[0]) for r in cursor.fetchall()]
        return []
    except Exception:
        return []
    finally:
        cursor.close()


def get_benefits_for_job(job_id: int) -> List[str]:
    """Get benefits for a job."""
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        # Check if table exists first
        cursor.execute("SELECT COUNT(*) FROM user_tables WHERE table_name = 'JOB_BENEFITS'")
        if cursor.fetchone()[0] > 0:
            cursor.execute("""
                SELECT benefit FROM job_benefits
                WHERE job_id = :job_id
                ORDER BY id
            """, {'job_id': job_id})
            return [_read_lob_value(r[0]) for r in cursor.fetchall()]
        return []
    except Exception:
        return []
    finally:
        cursor.close()


def save_match_result(match_data: Dict) -> None:
    """
    Save or update match result in database.
    Uses MERGE to handle upserts efficiently.
    """
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        # Check if match already exists
        cursor.execute("""
            SELECT id FROM job_match_results
            WHERE profile_id = :profile_id AND job_id = :job_id
        """, {
            'profile_id': match_data['profile_id'],
            'job_id': match_data['job_id']
        })
        
        existing = cursor.fetchone()
        
        if existing:
            # Update existing match
            cursor.execute("""
                UPDATE job_match_results SET
                    match_score = :match_score,
                    skill_score = :skill_score,
                    experience_score = :experience_score,
                    education_score = :education_score,
                    ai_score = :ai_score,
                    explanation = :explanation,
                    created_at = CURRENT_TIMESTAMP
                WHERE profile_id = :profile_id AND job_id = :job_id
            """, {
                'match_score': match_data['match_score'],
                'skill_score': match_data.get('skill_score'),
                'experience_score': match_data.get('experience_score'),
                'education_score': match_data.get('education_score'),
                'ai_score': match_data.get('ai_score'),
                'explanation': match_data.get('explanation'),
                'profile_id': match_data['profile_id'],
                'job_id': match_data['job_id']
            })
        else:
            # Insert new match
            cursor.execute("""
                INSERT INTO job_match_results (
                    profile_id, job_id,
                    match_score, skill_score,
                    experience_score, education_score,
                    ai_score, explanation
                ) VALUES (
                    :profile_id, :job_id,
                    :match_score, :skill_score,
                    :experience_score, :education_score,
                    :ai_score, :explanation
                )
            """, {
                'profile_id': match_data['profile_id'],
                'job_id': match_data['job_id'],
                'match_score': match_data['match_score'],
                'skill_score': match_data.get('skill_score'),
                'experience_score': match_data.get('experience_score'),
                'education_score': match_data.get('education_score'),
                'ai_score': match_data.get('ai_score'),
                'explanation': match_data.get('explanation')
            })
        
        conn.commit()
        logger.debug(f"Saved match: Profile {match_data['profile_id']} <-> Job {match_data['job_id']} ({match_data['match_score']:.1f}%)")
        
    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to save match result: {e}")
        raise
    finally:
        cursor.close()


def delete_old_matches(profile_id: Optional[int] = None, job_id: Optional[int] = None) -> None:
    """Delete old/stale matches (optional cleanup utility)."""
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        if profile_id and job_id:
            cursor.execute("""
                DELETE FROM job_match_results
                WHERE profile_id = :profile_id AND job_id = :job_id
            """, {'profile_id': profile_id, 'job_id': job_id})
        elif profile_id:
            cursor.execute("""
                DELETE FROM job_match_results
                WHERE profile_id = :profile_id
            """, {'profile_id': profile_id})
        elif job_id:
            cursor.execute("""
                DELETE FROM job_match_results
                WHERE job_id = :job_id
            """, {'job_id': job_id})
        
        conn.commit()
        
    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to delete old matches: {e}")
        raise
    finally:
        cursor.close()


# ============================================================================
# Core Matching Logic
# ============================================================================

async def calculate_job_match(profile_id: int, job: Dict) -> Dict:
    """
    Execute full 4-layer matching algorithm for one profile-job pair.
    
    Args:
        profile_id: Database ID of candidate profile
        job: Job dictionary with all fields
    
    Returns:
        Complete match result dictionary
    """
    try:
        # Gather candidate data
        conn = db_manager.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, user_id, full_name, total_experience_years
            FROM job_profiles WHERE id = :profile_id
        """, {'profile_id': profile_id})
        
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Profile {profile_id} not found")
        
        profile = {
            'id': row[0],
            'user_id': row[1],
            'full_name': row[2],
            'total_experience_years': row[3]
        }
        
        cursor.close()
        
        # Fetch supporting data
        candidate_skills = get_skills_for_profile(profile_id)
        education_data = get_education_for_profile(profile_id)
        experience_data = get_experience_for_profile(profile_id)
        job_skills = get_required_skills_for_job(job['id'])
        
        # Layer 1: Skill Score
        skill_score = calculate_skill_score(candidate_skills, job_skills)
        matched_skills = get_matched_skills(candidate_skills, job_skills)
        missing_skills = get_missing_skills(candidate_skills, job_skills)
        
        # Layer 2: Experience Score
        experience_score = calculate_experience_score(
            profile['total_experience_years'],
            job.get('min_experience_years'),
            job.get('max_experience_years')
        )
        
        # Layer 3: Education Score
        education_score = calculate_education_score(
            education_data[0]['degree'] if education_data else None,
            job.get('education_required')
        )
        
        # Layer 4: AI Semantic Score
        candidate_summary = build_candidate_summary(
            profile, candidate_skills, education_data, experience_data
        )
        job_summary = build_job_summary(job, job_skills)
        
        ai_score, ai_reasoning = calculate_ai_semantic_score(
            candidate_summary, job_summary
        )
        
        # Final Score Calculation
        final_score = calculate_final_match_score(
            skill_score, experience_score, education_score, ai_score
        )
        
        # Generate detailed report
        report = format_match_report(
            final_score, skill_score, experience_score,
            education_score, ai_score, ai_reasoning,
            matched_skills, missing_skills
        )
        
        logger.info(f"Match calculated: {profile['full_name']} <-> {job['title']} = {final_score:.1f}%")
        
        return {
            'profile_id': profile_id,
            'job_id': job['id'],
            'match_score': final_score,
            'skill_score': skill_score,
            'experience_score': experience_score,
            'education_score': education_score,
            'ai_score': ai_score,
            'explanation': ai_reasoning,
            'matched_skills': matched_skills,
            'missing_skills': missing_skills,
            'report': report
        }
        
    except Exception as e:
        logger.error(f"Error calculating match for profile {profile_id} and job {job.get('id')}: {e}")
        raise


async def run_matching_for_candidate(user_id: int, profile_id: int) -> Dict:
    """
    Match one candidate against all active jobs.
    
    Args:
        user_id: User ID
        profile_id: Profile ID
    
    Returns:
        Summary of matching results
    """
    logger.info(f"Starting matching for candidate {user_id} (profile {profile_id})")
    
    try:
        # Get all active jobs
        jobs = get_all_active_jobs()
        logger.info(f"Found {len(jobs)} active jobs to match against")
        
        if not jobs:
            return {'matched_count': 0, 'jobs_checked': 0}
        
        successful_matches = 0
        failed_matches = 0
        
        for job in jobs:
            try:
                # Calculate match
                result = await calculate_job_match(profile_id, job)
                
                # Save to database
                save_match_result(result)
                successful_matches += 1
                
                # Small delay to avoid overwhelming LLM API
                await asyncio.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Failed to match job {job['id']}: {e}")
                failed_matches += 1
                continue
        
        logger.info(
            f"Matching complete for candidate {user_id}: "
            f"{successful_matches} succeeded, {failed_matches} failed"
        )
        
        return {
            'matched_count': successful_matches,
            'jobs_checked': len(jobs),
            'failed_count': failed_matches
        }
        
    except Exception as e:
        logger.error(f"Batch matching failed for candidate {user_id}: {e}")
        raise


async def run_matching_for_job(job_id: int) -> Dict:
    """
    Match one job against all candidate profiles.
    
    Args:
        job_id: Job posting ID
    
    Returns:
        Summary of matching results
    """
    logger.info(f"Starting matching for job {job_id}")
    
    try:
        # Get job details
        conn = db_manager.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, title, company, description,
                   min_experience_years, max_experience_years,
                   education_required
            FROM job_postings WHERE id = :job_id
        """, {'job_id': job_id})
        
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Job {job_id} not found")
        
        job = {
            'id': row[0],
            'title': row[1],
            'company': row[2],
            'description': row[3],
            'min_experience_years': row[4],
            'max_experience_years': row[5],
            'education_required': row[6]
        }
        
        cursor.close()
        
        # Get all profiles
        profiles = get_all_profiles()
        logger.info(f"Found {len(profiles)} candidate profiles to match")
        
        if not profiles:
            return {'matched_count': 0, 'profiles_checked': 0}
        
        successful_matches = 0
        failed_matches = 0
        
        for profile in profiles:
            try:
                # Calculate match
                result = await calculate_job_match(profile['id'], job)
                
                # Save to database
                save_match_result(result)
                successful_matches += 1
                
                # Small delay to avoid overwhelming LLM API
                await asyncio.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Failed to match profile {profile['id']}: {e}")
                failed_matches += 1
                continue
        
        logger.info(
            f"Matching complete for job {job_id}: "
            f"{successful_matches} succeeded, {failed_matches} failed"
        )
        
        return {
            'matched_count': successful_matches,
            'profiles_checked': len(profiles),
            'failed_count': failed_matches
        }
        
    except Exception as e:
        logger.error(f"Batch matching failed for job {job_id}: {e}")
        raise


async def run_global_matching_batch() -> Dict:
    """
    Recalculate ALL matches (scheduled batch job).
    This is resource-intensive - run during off-hours.
    
    Returns:
        Batch processing summary
    """
    logger.info("Starting global matching batch job")
    start_time = datetime.now()
    
    try:
        # Clear old matches to avoid stale data
        conn = db_manager.get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM job_match_results")
        conn.commit()
        cursor.close()
        logger.info("Cleared old match results")
        
        # Get all jobs and profiles
        jobs = get_all_active_jobs()
        profiles = get_all_profiles()
        
        total_combinations = len(jobs) * len(profiles)
        logger.info(f"Processing {total_combinations} combinations ({len(jobs)} jobs × {len(profiles)} profiles)")
        
        successful = 0
        failed = 0
        
        for job in jobs:
            for profile in profiles:
                try:
                    result = await calculate_job_match(profile['id'], job)
                    save_match_result(result)
                    successful += 1
                    
                    # Rate limiting for LLM API
                    await asyncio.sleep(0.3)
                    
                except Exception as e:
                    logger.error(f"Match failed: {e}")
                    failed += 1
                    continue
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        logger.info(
            f"Global batch complete in {elapsed:.1f}s: "
            f"{successful} succeeded, {failed} failed"
        )
        
        return {
            'total_combinations': total_combinations,
            'successful': successful,
            'failed': failed,
            'elapsed_seconds': elapsed
        }
        
    except Exception as e:
        logger.error(f"Global batch job failed: {e}")
        raise
