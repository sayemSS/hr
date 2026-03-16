from fastapi import APIRouter, File, HTTPException, UploadFile, status, Depends
from app.core.config import get_settings
from app.candidate.services.extractor import extract_cv_data
from app.candidate.services.file_parser import (
    extract_text_from_file,
    extract_text_and_images,
    is_image_based_pdf,
)
from app.candidate.services.batch_matcher import (
    run_matching_for_candidate,
    get_all_active_jobs,
    get_required_skills_for_job,
    get_responsibilities_for_job,
    get_benefits_for_job,
)
from app.utils.helpers import (
    ExtractionError,
    FileParsingError,
    LLMAPIError,
    LLMTimeoutError,
    get_logger,
)
from app.candidate.schemas.auth_schema import RegisterSchema, LoginSchema, Token
from app.candidate.schemas.cv_schema import CVExtractedData
from app.core.security import hash_password, verify_password, create_access_token, get_current_user
from app.core.database import db_manager
import oracledb
import json

router = APIRouter(tags=["Candidate"])
logger = get_logger(__name__)

def ensure_candidate(user: dict) -> None:
    role = user.get("role")
    if role not in ("candidate", "admin"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")

def _to_text(val):
    try:
        # oracledb.LOB in Thick mode; Thin returns ThinLobImpl with .read()
        if hasattr(val, "read"):
            return val.read()
    except Exception:
        pass
    return val

@router.post("/save-profile")
async def save_profile(profile_data: CVExtractedData, current_user: dict = Depends(get_current_user)):
    ensure_candidate(current_user)
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        user_id = current_user["id"]
        
        # 1. Clear existing data for this user to avoid duplicates on re-save
        cursor.execute("DELETE FROM job_experiences WHERE user_id = :user_id_bv", {"user_id_bv": user_id})
        cursor.execute("DELETE FROM job_education WHERE user_id = :user_id_bv", {"user_id_bv": user_id})
        cursor.execute("DELETE FROM job_skills WHERE user_id = :user_id_bv", {"user_id_bv": user_id})
        cursor.execute("DELETE FROM job_projects WHERE user_id = :user_id_bv", {"user_id_bv": user_id})
        cursor.execute("DELETE FROM job_profiles WHERE user_id = :user_id_bv", {"user_id_bv": user_id})

        # 2. Insert into job_profiles
        cv_id = profile_data.cv_id
        
        if not cv_id:
            cursor.execute("SELECT id FROM job_cvs WHERE user_id = :user_id_bv ORDER BY uploaded_at DESC", {"user_id_bv": user_id})
            cv_row = cursor.fetchone()
            cv_id = cv_row[0] if cv_row else None
        
        if not cv_id:
            id_var = cursor.var(oracledb.NUMBER)
            cursor.execute(
                "INSERT INTO job_cvs (user_id, file_name) VALUES (:user_id_bv, :file_name_bv) RETURNING id INTO :id_out_bv",
                {"user_id_bv": user_id, "file_name_bv": "manual_entry", "id_out_bv": id_var}
            )
            cv_id = id_var.getvalue()[0]

        cursor.execute(
            """
            INSERT INTO job_profiles (user_id, cv_id, full_name, email, phone, linkedin, github, confidence_score, structured_data)
            VALUES (:user_id_bv, :cv_id_bv, :fname_bv, :email_bv, :phone_bv, :linkedin_bv, :github_bv, :conf_bv, :sdata_bv)
            """,
            {
                "user_id_bv": user_id,
                "cv_id_bv": cv_id,
                "fname_bv": profile_data.name,
                "email_bv": profile_data.email,
                "phone_bv": profile_data.phone,
                "linkedin_bv": profile_data.linkedin,
                "github_bv": profile_data.github,
                "conf_bv": profile_data.confidence_score * 100,
                "sdata_bv": profile_data.model_dump_json()
            }
        )

        # 3. Insert into job_experiences
        for exp in profile_data.experience:
            cursor.execute(
                """
                INSERT INTO job_experiences (user_id, company, role, start_date, end_date, description)
                VALUES (:user_id_bv, :comp_bv, :role_bv, :start_bv, :end_bv, :desc_bv)
                """,
                {
                    "user_id_bv": user_id,
                    "comp_bv": exp.company,
                    "role_bv": exp.role,
                    "start_bv": exp.start_date,
                    "end_bv": exp.end_date,
                    "desc_bv": exp.details
                }
            )

        # 4. Insert into job_education
        for edu in profile_data.education:
            cursor.execute(
                """
                INSERT INTO job_education (user_id, institution, degree, start_date, end_date, details)
                VALUES (:user_id_bv, :inst_bv, :deg_bv, :start_bv, :end_bv, :det_bv)
                """,
                {
                    "user_id_bv": user_id,
                    "inst_bv": edu.institution,
                    "deg_bv": edu.degree,
                    "start_bv": edu.start_date,
                    "end_bv": edu.end_date,
                    "det_bv": edu.details
                }
            )

        # 5. Insert into job_skills
        for skill in profile_data.skills:
            # Split by comma if the AI returned multiple skills in one string
            split_skills = skill.split(",")
            for s in split_skills:
                clean_skill = s.strip()
                if clean_skill:
                    cursor.execute(
                        "INSERT INTO job_skills (user_id, skill_name) VALUES (:user_id_bv, :skill_bv)",
                        {"user_id_bv": user_id, "skill_bv": clean_skill}
                    )

        # 6. Insert into job_projects (from additional_sections)
        for section in profile_data.additional_sections:
            if "project" in section.section_name.lower():
                for item in section.items:
                    parts = item.split(":", 1)
                    title = parts[0].strip() if len(parts) > 0 else "Project"
                    desc = parts[1].strip() if len(parts) > 1 else item
                    cursor.execute(
                        "INSERT INTO job_projects (user_id, title, description) VALUES (:user_id_bv, :title_bv, :desc_bv)",
                        {"user_id_bv": user_id, "title_bv": title, "desc_bv": desc}
                    )

        conn.commit()
        return {"status": "success", "message": "Profile saved successfully"}
        
    except Exception as e:
        conn.rollback()
        logger.error(f"Error saving profile: {e}")
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
    finally:
        cursor.close()

@router.post("/register", response_model=Token)
async def register(user_data: RegisterSchema):
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        # Check if user already exists
        cursor.execute("SELECT id FROM job_users WHERE email = :email_bv", {"email_bv": user_data.email})
        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="Email already registered")
        
        # Validate role
        role = user_data.role
        if role not in ("candidate", "recruiter"):
            raise HTTPException(status_code=400, detail="Invalid role")
        
        # Hash password and insert user
        hashed_pwd = hash_password(user_data.password)
        
        # Correctly handle Oracle RETURNING INTO with python-oracledb
        id_var = cursor.var(oracledb.NUMBER)
        cursor.execute(
            """
            INSERT INTO job_users (full_name, email, password_hash, role)
            VALUES (:fname_bv, :email_bv, :pwd_bv, :role_bv)
            RETURNING id INTO :id_out_bv
            """,
            {
                "fname_bv": user_data.full_name,
                "email_bv": user_data.email,
                "pwd_bv": hashed_pwd,
                "role_bv": role,
                "id_out_bv": id_var
            }
        )
        conn.commit()
        
        new_user_id = id_var.getvalue()[0]
        logger.info(f"Successfully registered user with ID: {new_user_id}")
        
        # Create access token with role
        access_token = create_access_token(data={"sub": user_data.email, "role": role})
        return {"access_token": access_token, "token_type": "bearer"}
        
    except Exception as e:
        conn.rollback()
        if isinstance(e, HTTPException):
            raise e
        logger.error(f"Registration error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during registration")
    finally:
        cursor.close()

@router.post("/login", response_model=Token)
async def login(login_data: LoginSchema):
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        settings = get_settings()
        cursor.execute(
            "SELECT email, password_hash, is_active, role FROM job_users WHERE email = :email_bv", 
            {"email_bv": login_data.email}
        )
        user = cursor.fetchone()
        if not user:
            # Optional: provision default recruiter in development if enabled
            if (
                settings.enable_default_recruiter_login
                and login_data.email.lower() == settings.default_recruiter_email.lower()
                and login_data.password == settings.default_recruiter_password
            ):
                # Ensure recruiter user exists
                try:
                    id_var = cursor.var(oracledb.NUMBER)
                    cursor.execute(
                        """
                        INSERT INTO job_users (full_name, email, password_hash, role)
                        VALUES (:fname, :email, :phash, :role)
                        RETURNING id INTO :id_out
                        """,
                        {
                            "fname": "Default Recruiter",
                            "email": settings.default_recruiter_email,
                            "phash": hash_password(settings.default_recruiter_password),
                            "role": "recruiter",
                            "id_out": id_var,
                        },
                    )
                    conn.commit()
                except Exception:
                    conn.rollback()
                    # Ignore if unique constraint hit (user already exists)
                # Re-fetch
                cursor.execute(
                    "SELECT email, password_hash, is_active, role FROM job_users WHERE email = :email_bv", 
                    {"email_bv": login_data.email}
                )
                user = cursor.fetchone()
            if not user:
                raise HTTPException(status_code=400, detail="Invalid email or password")
        db_email, db_password_hash, db_is_active, db_role = user
        if login_data.role and login_data.role != db_role:
            raise HTTPException(status_code=403, detail="Role mismatch")
        if not verify_password(login_data.password, db_password_hash):
            raise HTTPException(status_code=400, detail="Invalid email or password")
        if db_is_active == 0:
            raise HTTPException(status_code=403, detail="Account disabled")
        access_token = create_access_token(data={"sub": db_email, "role": db_role})
        return {"access_token": access_token, "token_type": "bearer"}
        
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        logger.error(f"Login error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during login")
    finally:
        cursor.close()

@router.get("/profile")
async def get_profile(current_user: dict = Depends(get_current_user)):
    ensure_candidate(current_user)
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        user_id = current_user["id"]
        
        # Fetch profile
        cursor.execute(
            "SELECT id, cv_id, full_name, email, phone, linkedin, github, confidence_score, structured_data, created_at FROM job_profiles WHERE user_id = :user_id_bv",
            {"user_id_bv": user_id}
        )
        profile_row = cursor.fetchone()
        
        if not profile_row:
            return {"status": "no_profile"}
            
        profile_id, cv_id, full_name, email, phone, linkedin, github, confidence_score, structured_data, created_at = profile_row
        
        # Fetch skills
        cursor.execute("SELECT skill_name FROM job_skills WHERE user_id = :user_id_bv", {"user_id_bv": user_id})
        skills = [row[0] for row in cursor.fetchall()]
        
        # Fetch experiences
        cursor.execute(
            "SELECT company, role, start_date, end_date, description FROM job_experiences WHERE user_id = :user_id_bv",
            {"user_id_bv": user_id}
        )
        experiences = [
            {
                "company": row[0],
                "role": row[1],
                "start_date": row[2],
                "end_date": row[3],
                "details": _to_text(row[4])
            }
            for row in cursor.fetchall()
        ]
        
        # Fetch education
        cursor.execute(
            "SELECT institution, degree, start_date, end_date, details FROM job_education WHERE user_id = :user_id_bv",
            {"user_id_bv": user_id}
        )
        education = [
            {
                "institution": row[0],
                "degree": row[1],
                "start_date": row[2],
                "end_date": row[3],
                "details": _to_text(row[4])
            }
            for row in cursor.fetchall()
        ]

        # Fetch projects
        cursor.execute(
            "SELECT title, description, tech_stack FROM job_projects WHERE user_id = :user_id_bv",
            {"user_id_bv": user_id}
        )
        projects = [
            {
                "title": row[0],
                "description": _to_text(row[1]),
                "tech_stack": row[2]
            }
            for row in cursor.fetchall()
        ]
        
        sd = None
        if structured_data:
            # Oracle may return a LOB; normalize to text first
            if hasattr(structured_data, "read"):
                try:
                    structured_data = structured_data.read()
                except Exception:
                    structured_data = None
            if isinstance(structured_data, (str, bytes, bytearray)):
                sd = json.loads(structured_data)
            elif isinstance(structured_data, dict):
                sd = structured_data
            else:
                try:
                    sd = json.loads(str(structured_data))
                except Exception:
                    sd = None

        return {
            "status": "success",
            "profile": {
                "id": profile_id,
                "cv_id": cv_id,
                "full_name": full_name,
                "email": email,
                "phone": phone,
                "linkedin": linkedin,
                "github": github,
                "confidence_score": confidence_score,
                "created_at": created_at.isoformat() if created_at else None,
                "skills": skills,
                "experience": experiences,
                "education": education,
                "projects": projects,
                "structured_data": sd
            }
        }
        
    except Exception as e:
        logger.error(f"Error fetching profile: {e}")
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
    finally:
        cursor.close()

@router.post("/upload-cv")
async def upload_cv(file: UploadFile = File(...), current_user: dict = Depends(get_current_user)):
    ensure_candidate(current_user)
    settings = get_settings()

    if file.content_type not in settings.allowed_file_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only PDF and DOCX are allowed.",
        )

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)

    if size_mb > settings.max_file_size_mb:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Max size is {settings.max_file_size_mb} MB.",
        )

    # 1. Store the CV in the database BLOB column
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    cv_id = None
    try:
        id_var = cursor.var(oracledb.NUMBER)
        cursor.execute(
            """
            INSERT INTO job_cvs (user_id, file_name, file_data)
            VALUES (:user_id_bv, :file_name_bv, :file_data_bv)
            RETURNING id INTO :id_out_bv
            """,
            {
                "user_id_bv": current_user["id"],
                "file_name_bv": file.filename,
                "file_data_bv": contents,
                "id_out_bv": id_var
            }
        )
        conn.commit()
        cv_id = id_var.getvalue()[0]
        logger.info(f"Successfully stored CV in BLOB for user {current_user['id']}, CV ID: {cv_id}")
    except Exception as e:
        conn.rollback()
        logger.error(f"Error storing CV BLOB: {e}")
        # We continue even if storage fails, but maybe we should raise error?
        # Let's raise error as storage is critical now
        raise HTTPException(status_code=500, detail=f"Failed to store CV in database: {str(e)}")
    finally:
        cursor.close()

    # 2. Extract text + page images (Vision fallback for Canva/scanned PDFs)
    try:
        text, page_images = extract_text_and_images(contents, file.filename, file.content_type)
    except FileParsingError as exc:
        logger.error("File parsing error", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to parse file.",
        ) from exc

    if is_image_based_pdf(text):
        logger.info(f"Image-based PDF detected for user {current_user['id']} — Groq Vision will be used")

    try:
        cv_data = extract_cv_data(text, page_images_b64=page_images)
    except LLMTimeoutError as exc:
        logger.error("LLM timeout error", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="LLM request timed out.",
        ) from exc
    except LLMAPIError as exc:
        logger.error("LLM API error", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM API error.",
        ) from exc
    except ExtractionError as exc:
        logger.error("Extraction error", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to extract data from CV.",
        ) from exc

    # Return data + cv_id
    response_data = cv_data.model_dump()
    response_data["cv_id"] = cv_id
    return response_data


@router.get("/jobs/recommended")
async def get_recommended_jobs(current_user: dict = Depends(get_current_user)):
    """
    Fetch jobs ranked by match score for this candidate.
    Triggers matching engine if no cached results exist.
    """
    ensure_candidate(current_user)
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
            return {"status": "no_profile", "jobs": []}
        
        profile_id = profile_row[0]
        
        # Check for existing matches (cached results)
        cursor.execute("""
            SELECT mr.id, mr.job_id, mr.match_score, mr.skill_score, 
                   mr.experience_score, mr.education_score, mr.ai_score,
                   mr.explanation, mr.created_at
            FROM job_match_results mr
            WHERE mr.profile_id = :profile_id
            ORDER BY mr.match_score DESC
            FETCH FIRST 20 ROWS ONLY
        """, {"profile_id": profile_id})
        
        matches = cursor.fetchall()
        
        # If no matches exist, trigger batch matching
        if not matches:
            logger.info(f"No cached matches for user {user_id}, triggering batch matching")
            await run_matching_for_candidate(user_id, profile_id)
            
            # Re-fetch matches
            cursor.execute("""
                SELECT mr.id, mr.job_id, mr.match_score, mr.skill_score, 
                       mr.experience_score, mr.education_score, mr.ai_score,
                       mr.explanation, mr.created_at
                FROM job_match_results mr
                WHERE mr.profile_id = :profile_id
                ORDER BY mr.match_score DESC
                FETCH FIRST 20 ROWS ONLY
            """, {"profile_id": profile_id})
            matches = cursor.fetchall()
        
        # Build enriched job list
        jobs = []
        for match in matches:
            match_id, job_id, match_score, skill_score, exp_score, edu_score, ai_score, explanation, created_at = match
            
            # Handle explanation CLOB properly
            explanation_text = _to_text(explanation) if explanation else None
            
            # Fetch job details with ALL fields
            cursor.execute("""
                SELECT id, title, company, location, job_type, work_mode,
                       description, salary_min, salary_max, currency,
                       min_experience_years, max_experience_years, education_required,
                       department, openings, timezone, remote_allowed,
                       required_experience_years, status, deadline, created_at
                FROM job_postings
                WHERE id = :job_id
            """, {"job_id": job_id})
            
            job_row = cursor.fetchone()
            if not job_row:
                continue
            
            job_columns = ['id', 'title', 'company', 'location', 'job_type', 'work_mode',
                          'description', 'salary_min', 'salary_max', 'currency',
                          'min_experience_years', 'max_experience_years', 'education_required',
                          'department', 'openings', 'timezone', 'remote_allowed',
                          'required_experience_years', 'status', 'deadline', 'created_at']
            job_dict = {
                'id': job_row[0],
                'title': job_row[1],
                'company': job_row[2],
                'location': job_row[3],
                'job_type': job_row[4],
                'work_mode': job_row[5],
                'description': _to_text(job_row[6]),  # Read CLOB properly - FULL description
                'salary_min': job_row[7],
                'salary_max': job_row[8],
                'currency': job_row[9],
                'min_experience_years': job_row[10],
                'max_experience_years': job_row[11],
                'education_required': job_row[12],
                'department': job_row[13],
                'openings': job_row[14],
                'timezone': job_row[15],
                'remote_allowed': bool(job_row[16]) if job_row[16] is not None else False,
                'required_experience_years': job_row[17],
                'status': job_row[18],
                'deadline': job_row[19].isoformat() if job_row[19] else None,
                'created_at': job_row[20].isoformat() if job_row[20] else None
            }
            
            # Fetch job skills
            job_dict['skills'] = get_required_skills_for_job(job_id)
            
            # Fetch responsibilities and benefits
            job_dict['responsibilities'] = get_responsibilities_for_job(job_id)
            job_dict['benefits'] = get_benefits_for_job(job_id)
            
            # Calculate missing skills for gap analysis
            cursor.execute("""
                SELECT skill_name FROM job_skills WHERE user_id = :user_id
            """, {"user_id": user_id})
            candidate_skills = [r[0] for r in cursor.fetchall()]
            
            matched_skills = set(candidate_skills) & set(job_dict['skills'])
            missing_skills = set(job_dict['skills']) - set(candidate_skills)
            
            jobs.append({
                "id": job_dict['id'],
                "title": job_dict['title'],
                "company": job_dict['company'],
                "location": job_dict['location'],
                "job_type": job_dict['job_type'],
                "work_mode": job_dict['work_mode'],
                "description": job_dict['description'],  # FULL job description
                "salary_min": job_dict['salary_min'],
                "salary_max": job_dict['salary_max'],
                "currency": job_dict['currency'],
                "min_experience_years": job_dict['min_experience_years'],
                "max_experience_years": job_dict['max_experience_years'],
                "education_required": job_dict['education_required'],
                "department": job_dict['department'],
                "openings": job_dict['openings'],
                "timezone": job_dict['timezone'],
                "remote_allowed": job_dict['remote_allowed'],
                "required_experience_years": job_dict['required_experience_years'],
                "status": job_dict['status'],
                "deadline": job_dict['deadline'],
                "skills": job_dict['skills'],
                "responsibilities": job_dict['responsibilities'],
                "benefits": job_dict['benefits'],
                "match_score": float(match_score),
                "skill_score": float(skill_score) if skill_score else None,
                "experience_score": float(exp_score) if exp_score else None,
                "education_score": float(edu_score) if edu_score else None,
                "ai_score": float(ai_score) if ai_score else None,
                "explanation": explanation_text,
                "matched_skills": list(matched_skills),
                "missing_skills": list(missing_skills),
                "created_at": job_dict['created_at']
            })
        
        return {"status": "success", "jobs": jobs}
        
    except Exception as e:
        logger.error(f"Error fetching recommended jobs: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch job recommendations: {str(e)}")
    finally:
        cursor.close()


@router.post("/match/trigger")
async def trigger_matching(current_user: dict = Depends(get_current_user)):
    """
    Manually trigger job matching for this candidate.
    Useful for testing or forcing recalculation.
    """
    ensure_candidate(current_user)
    conn = db_manager.get_connection()
    cursor = conn.cursor()
    
    try:
        user_id = current_user["id"]
        
        # Get profile
        cursor.execute("""
            SELECT id FROM job_profiles WHERE user_id = :user_id
        """, {"user_id": user_id})
        profile_row = cursor.fetchone()
        
        if not profile_row:
            raise HTTPException(status_code=400, detail="No profile found. Please upload your CV first.")
        
        profile_id = profile_row[0]
        
        # Delete old matches to force recalculation
        cursor.execute("""
            DELETE FROM job_match_results WHERE profile_id = :profile_id
        """, {"profile_id": profile_id})
        conn.commit()
        
        # Trigger batch matching
        result = await run_matching_for_candidate(user_id, profile_id)
        
        return {
            "status": "success",
            "message": "Matching completed successfully",
            "matched_count": result.get('matched_count', 0),
            "jobs_checked": result.get('jobs_checked', 0)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        logger.error(f"Error triggering matching: {e}")
        raise HTTPException(status_code=500, detail=f"Matching failed: {str(e)}")
    finally:
        cursor.close()
