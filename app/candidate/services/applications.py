"""
Application API Routes - Manage job applications
"""
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from typing import List
from app.core.database import db_manager
from app.core.security import get_current_user
from app.candidate.schemas.application_schema import (
    ApplicationCreate,
    ApplicationResponse,
    ApplicationStatusUpdate,
    PipelineStatistics,
    ApplicationWithDetails
)
from app.utils.helpers import get_logger
import oracledb

logger = get_logger(__name__)
router = APIRouter(prefix="/applications", tags=["Applications"])


def _to_text(val):
    """Convert Oracle LOB to text if needed"""
    try:
        if hasattr(val, "read"):
            return val.read()
    except Exception:
        pass
    return val


@router.post("", response_model=ApplicationResponse, status_code=status.HTTP_201_CREATED)
async def apply_to_job(
    application_data: ApplicationCreate,
    current_user: dict = Depends(get_current_user)
):
    """
    Candidate applies to a job.
    Creates a new application record.
    """
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        user_id = current_user["id"]
        
        # Get profile ID for this user
        cursor.execute("""
            SELECT id FROM job_profiles WHERE user_id = :user_id
        """, {"user_id": user_id})
        profile_row = cursor.fetchone()
        
        if not profile_row:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No profile found. Please upload your CV first."
            )
        
        profile_id = profile_row[0]
        
        # Check if job exists
        cursor.execute("""
            SELECT id, status FROM job_postings WHERE id = :job_id
        """, {"job_id": application_data.job_id})
        job_row = cursor.fetchone()
        
        if not job_row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found"
            )
        
        if job_row[1] != 'open':
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This job is no longer accepting applications"
            )
        
        # Try to insert application
        try:
            cursor.execute("""
                INSERT INTO job_applications (
                    job_id, 
                    profile_id, 
                    status, 
                    source,
                    cover_letter
                ) VALUES (
                    :job_id, 
                    :profile_id, 
                    'applied', 
                    'manual',
                    :cover_letter
                ) RETURNING id INTO :id_out
            """, {
                "job_id": application_data.job_id,
                "profile_id": profile_id,
                "cover_letter": application_data.cover_letter,
                "id_out": cursor.var(oracledb.NUMBER)
            })
            
            application_id = cursor.fetchone()[0]
            conn.commit()
            
            logger.info(f"Application created: Job {application_data.job_id}, Profile {profile_id}")
            
            # Return the created application
            cursor.execute("""
                SELECT id, job_id, profile_id, status, applied_at
                FROM job_applications WHERE id = :app_id
            """, {"app_id": application_id})
            
            row = cursor.fetchone()
            
            return ApplicationResponse(
                id=row[0],
                job_id=row[1],
                profile_id=row[2],
                status=row[3],
                applied_at=row[4]
            )
            
        except oracledb.IntegrityError as e:
            if "UNIQUE_JOB_APPLICATION" in str(e):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="You have already applied to this job"
                )
            raise
        
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        logger.error(f"Error creating application: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create application: {str(e)}"
        )
    finally:
        cursor.close()


@router.get("/my-applications", response_model=List[ApplicationResponse])
async def get_my_applications(current_user: dict = Depends(get_current_user)):
    """
    Get all applications for the current candidate.
    Shows application status and job details.
    """
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        user_id = current_user["id"]
        
        # Get profile ID
        cursor.execute("""
            SELECT id FROM job_profiles WHERE user_id = :user_id
        """, {"user_id": user_id})
        profile_row = cursor.fetchone()
        
        if not profile_row:
            return []
        
        profile_id = profile_row[0]
        
        # Get all applications with job details
        cursor.execute("""
            SELECT 
                a.id, a.job_id, a.profile_id, a.status, 
                a.applied_at, a.reviewed_at, a.last_status_change_at,
                a.recruiter_notes, a.rating,
                j.title as job_title, j.company as company_name
            FROM job_applications a
            JOIN job_postings j ON a.job_id = j.id
            WHERE a.profile_id = :profile_id
            ORDER BY a.applied_at DESC
        """, {"profile_id": profile_id})
        
        applications = []
        for row in cursor.fetchall():
            applications.append(ApplicationResponse(
                id=row[0],
                job_id=row[1],
                profile_id=row[2],
                status=row[3],
                applied_at=row[4],
                reviewed_at=row[5],
                last_status_change_at=row[6],
                recruiter_notes=_to_text(row[7]),
                rating=float(row[8]) if row[8] else None,
                job_title=row[9],
                company_name=row[10]
            ))
        
        return applications
        
    except Exception as e:
        logger.error(f"Error fetching applications: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch applications: {str(e)}"
        )
    finally:
        cursor.close()


@router.post("/{application_id}/withdraw", response_model=ApplicationResponse)
async def withdraw_application(
    application_id: int,
    current_user: dict = Depends(get_current_user)
):
    """
    Candidate withdraws their application.
    Changes status to 'withdrawn' and prevents further recruiter actions.
    """
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        user_id = current_user["id"]
        
        # Get profile ID for this user
        cursor.execute("""
            SELECT id FROM job_profiles WHERE user_id = :user_id
        """, {"user_id": user_id})
        profile_row = cursor.fetchone()
        
        if not profile_row:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No profile found"
            )
        
        profile_id = profile_row[0]
        
        # Update application status to withdrawn
        cursor.execute("""
            UPDATE job_applications SET
                status = 'withdrawn',
                last_status_change_at = CURRENT_TIMESTAMP,
                last_updated_by = :updated_by
            WHERE id = :app_id AND profile_id = :profile_id
            RETURNING id, job_id, profile_id, status, applied_at, 
                      reviewed_at, last_status_change_at, recruiter_notes, rating
        """, {
            "app_id": application_id,
            "profile_id": profile_id,
            "updated_by": user_id
        })
        
        row = cursor.fetchone()
        
        if not row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Application not found or you don't have permission to withdraw it"
            )
        
        conn.commit()
        
        logger.info(f"Application {application_id} withdrawn by candidate")
        
        return ApplicationResponse(
            id=row[0],
            job_id=row[1],
            profile_id=row[2],
            status=row[3],
            applied_at=row[4],
            reviewed_at=row[5],
            last_status_change_at=row[6],
            recruiter_notes=_to_text(row[7]),
            rating=float(row[8]) if row[8] else None
        )
        
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        logger.error(f"Error withdrawing application: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to withdraw application: {str(e)}"
        )
    finally:
        cursor.close()


@router.delete("/{application_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_application(
    application_id: int,
    current_user: dict = Depends(get_current_user)
):
    """
    Delete an application (only allowed if in 'applied' status).
    Use withdraw instead if the application has been reviewed.
    """
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        user_id = current_user["id"]
        
        # Get profile ID
        cursor.execute("""
            SELECT id FROM job_profiles WHERE user_id = :user_id
        """, {"user_id": user_id})
        profile_row = cursor.fetchone()
        
        if not profile_row:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No profile found"
            )
        
        profile_id = profile_row[0]
        
        # Check if application exists and belongs to this user
        cursor.execute("""
            SELECT status FROM job_applications 
            WHERE id = :app_id AND profile_id = :profile_id
        """, {"app_id": application_id, "profile_id": profile_id})
        app_row = cursor.fetchone()
        
        if not app_row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Application not found"
            )
        
        # Only allow deletion if still in 'applied' status
        if app_row[0] != 'applied':
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Can only delete applications in 'applied' status. Use withdraw endpoint for reviewed applications."
            )
        
        # Delete the application
        cursor.execute("""
            DELETE FROM job_applications WHERE id = :app_id AND profile_id = :profile_id
        """, {"app_id": application_id, "profile_id": profile_id})
        
        conn.commit()
        
        logger.info(f"Application {application_id} deleted by candidate")
        
        return JSONResponse(content={"message": "Application deleted successfully"})
        
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        logger.error(f"Error deleting application: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete application: {str(e)}"
        )
    finally:
        cursor.close()


@router.get("/job/{job_id}", response_model=List[ApplicationResponse])
async def get_job_applications(
    job_id: int,
    current_user: dict = Depends(get_current_user)
):
    """
    Get all applications for a specific job (Recruiter view).
    Only accessible by recruiter or admin.
    """
    from app.recruiter.api.routes import ensure_recruiter
    
    # Verify recruiter access
    ensure_recruiter(current_user)
    
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        # Get all applications for this job with candidate details
        cursor.execute("""
            SELECT 
                a.id, a.job_id, a.profile_id, a.status,
                a.applied_at, a.reviewed_at, a.last_status_change_at,
                a.recruiter_notes, a.rating,
                p.full_name as candidate_name, p.email as candidate_email,
                mr.match_score
            FROM job_applications a
            JOIN job_profiles p ON a.profile_id = p.id
            LEFT JOIN job_match_results mr 
                ON a.job_id = mr.job_id AND a.profile_id = mr.profile_id
            WHERE a.job_id = :job_id
            ORDER BY a.applied_at DESC
        """, {"job_id": job_id})
        
        applications = []
        for row in cursor.fetchall():
            applications.append(ApplicationResponse(
                id=row[0],
                job_id=row[1],
                profile_id=row[2],
                status=row[3],
                applied_at=row[4],
                reviewed_at=row[5],
                last_status_change_at=row[6],
                recruiter_notes=_to_text(row[7]),
                rating=float(row[8]) if row[8] else None,
                candidate_name=row[9],
                candidate_email=row[10],
                match_score=float(row[11]) if row[11] else None
            ))
        
        return applications
        
    except Exception as e:
        logger.error(f"Error fetching job applications: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch applications: {str(e)}"
        )
    finally:
        cursor.close()


@router.patch("/{application_id}/status", response_model=ApplicationResponse)
async def update_application_status(
    application_id: int,
    update_data: ApplicationStatusUpdate,
    current_user: dict = Depends(get_current_user)
):
    """
    Update application status (Recruiter action).
    Moves candidate through hiring pipeline.
    """
    from app.recruiter.api.routes import ensure_recruiter
    
    ensure_recruiter(current_user)
    
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        user_id = current_user["id"]
        
        # Update application
        cursor.execute("""
            UPDATE job_applications SET
                status = :status,
                recruiter_notes = COALESCE(:notes, recruiter_notes),
                rating = COALESCE(:rating, rating),
                reviewed_at = CASE 
                    WHEN reviewed_at IS NULL THEN CURRENT_TIMESTAMP 
                    ELSE reviewed_at 
                END,
                last_status_change_at = CURRENT_TIMESTAMP,
                last_updated_by = :updated_by
            WHERE id = :app_id
            RETURNING id, job_id, profile_id, status, applied_at, 
                      reviewed_at, last_status_change_at, recruiter_notes, rating
        """, {
            "status": update_data.status,
            "notes": update_data.recruiter_notes,
            "rating": update_data.rating,
            "updated_by": user_id,
            "app_id": application_id
        })
        
        row = cursor.fetchone()
        
        if not row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Application not found"
            )
        
        conn.commit()
        
        logger.info(f"Application {application_id} status updated to {update_data.status}")
        
        return ApplicationResponse(
            id=row[0],
            job_id=row[1],
            profile_id=row[2],
            status=row[3],
            applied_at=row[4],
            reviewed_at=row[5],
            last_status_change_at=row[6],
            recruiter_notes=_to_text(row[7]),
            rating=float(row[8]) if row[8] else None
        )
        
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        logger.error(f"Error updating application status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update application: {str(e)}"
        )
    finally:
        cursor.close()


@router.get("/stats/{job_id}", response_model=PipelineStatistics)
async def get_pipeline_statistics(
    job_id: int,
    current_user: dict = Depends(get_current_user)
):
    """
    Get recruitment pipeline statistics for a job.
    Shows breakdown of applications by status.
    """
    from app.recruiter.api.routes import ensure_recruiter
    
    ensure_recruiter(current_user)
    
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        # Get total count
        cursor.execute("""
            SELECT COUNT(*) FROM job_applications WHERE job_id = :job_id
        """, {"job_id": job_id})
        total = cursor.fetchone()[0]
        
        # Get count by status
        cursor.execute("""
            SELECT status, COUNT(*) as cnt
            FROM job_applications
            WHERE job_id = :job_id
            GROUP BY status
        """, {"job_id": job_id})
        
        by_status = {}
        for row in cursor.fetchall():
            by_status[row[0]] = row[1]
        
        # Get pending review count
        cursor.execute("""
            SELECT COUNT(*) FROM job_applications
            WHERE job_id = :job_id AND status IN ('applied', 'screening')
        """, {"job_id": job_id})
        pending_review = cursor.fetchone()[0]
        
        # Get shortlisted count
        cursor.execute("""
            SELECT COUNT(*) FROM job_applications
            WHERE job_id = :job_id AND status = 'shortlisted'
        """, {"job_id": job_id})
        shortlisted = cursor.fetchone()[0]
        
        # Get rejected count
        cursor.execute("""
            SELECT COUNT(*) FROM job_applications
            WHERE job_id = :job_id AND status = 'rejected'
        """, {"job_id": job_id})
        rejected = cursor.fetchone()[0]
        
        return PipelineStatistics(
            total_applications=total,
            by_status=by_status,
            pending_review=pending_review,
            shortlisted=shortlisted,
            rejected=rejected
        )
        
    except Exception as e:
        logger.error(f"Error fetching pipeline statistics: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch statistics: {str(e)}"
        )
    finally:
        cursor.close()
