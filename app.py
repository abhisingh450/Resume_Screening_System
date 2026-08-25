import streamlit as st
import pandas as pd
import numpy as np
import pdfplumber
import re
import time
import datetime
import plotly.express as px
import mysql.connector
import bcrypt
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# -------------------------------------------------------------
# 1. Page Configuration & Custom CSS Injection
# -------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Screener & Ranker",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<!-- Import Poppins Font from Google Fonts -->
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">

<!-- Import Font Awesome Icons -->
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">

<style>
    [data-testid="stHeader"] {
        background-color: transparent !important;
    }

    /* HIDE BROKEN ICON TEXT (keyboard_double_arrow_right) */
    [data-testid="collapsedControl"] > * {
        display: none !important;
    }

    /* INJECT '>>>' ARROW */
    [data-testid="collapsedControl"]::after {
        content: ">>>" !important;
        color: #4A6FA5 !important;
        font-family: 'Poppins', sans-serif !important;
        font-size: 22px !important;
        font-weight: 800 !important;
        letter-spacing: 1px !important;
        padding-left: 15px !important;
        cursor: pointer !important;
    }

    /* Main Background */
    .stApp {
        background-color: #FDF0D5 !important; 
    }

    /* Prevent global font override from breaking Streamlit's native UI icons */
    html, body, [class*="css"]:not([class*="material-symbols"]), .stApp, .stMarkdown, p, span:not([class*="material-symbols"]), label, input, button, select, textarea {
        font-family: 'Poppins', sans-serif !important;
    }

    /* Font Awesome Icon Rules */
    .fa, .fas, .far, .fal, .fab {
        font-family: "Font Awesome 6 Free", "Font Awesome 6 Brands" !important;
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Poppins', sans-serif !important;
        color: #4A6FA5 !important;
        font-weight: 700 !important;
    }

    /* Spacing & Style for Input Field Labels */
    .field-label {
        font-weight: 600 !important;
        font-size: 14px !important;
        color: #2D3748 !important;
        margin-top: 18px !important;
        margin-bottom: 6px !important;
        display: block !important;
    }

    /* Custom Input Fields */
    .stTextInput>div>div>input, .stSelectbox>div>div>div, .stTextArea>div>div>textarea {
        background-color: #2D3748 !important;
        color: #FFFFFF !important;
        border: 1px solid #4A6FA5 !important;
        border-radius: 8px !important;
        font-family: 'Poppins', sans-serif !important;
    }

    /* Buttons Style */
    .stButton>button {
        background-color: #4A6FA5 !important;
        color: white !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-family: 'Poppins', sans-serif !important;
        border: none !important;
        transition: all 0.3s ease !important;
        padding: 0.5rem 1rem !important;
        margin-top: 10px !important;
    }
    
    .stButton>button:hover {
        background-color: #6B8EB5 !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(74, 111, 165, 0.3) !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 20px !important;
        font-weight: 600 !important;
        white-space: normal !important;
        word-break: break-word !important;
        line-height: 1.3 !important;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 13px !important;
    }

    [data-testid="stFileUploader"] section button {
        min-width: 140px !important;
        padding: 6px 16px !important;
    }

    [data-testid="stFileUploader"] section button span {
        display: none !important;
    }

    [data-testid="stFileUploader"] section button::before {
        content: "Upload" !important;
        font-size: 14px !important;
        font-weight: 500 !important;
    }

    .val-err {
        color: #E53E3E;
        font-size: 12px;
        margin-top: 2px;
        margin-bottom: 8px;
        display: block;
        font-weight: 500;
    }
    .val-ok {
        color: #38A169;
        font-size: 12px;
        margin-top: 2px;
        margin-bottom: 8px;
        display: block;
        font-weight: 500;
    }
</style>
"""

# Inject CSS into Streamlit
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -------------------------------------------------------------
# 2. Database Connection & Auth Helpers
# -------------------------------------------------------------
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',  #Put your mySQL password here  
    'database': 'resume_screener_db'
}

def get_db_connection():
    """Returns a connection to the MySQL database."""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except mysql.connector.Error as err:
        st.error(f"Database Connection Error: {err}")
        return None

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def check_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode('utf-8'), hashed.encode('utf-8'))

def validate_user_input(full_name, email, phone, password):
    if not re.match(r"^[A-Za-z\s]{2,}$", full_name):
        return False, "Full Name must contain only letters and spaces (min 2 characters)."
    if not re.match(r"^[\w\.-]+@[\w\.-]+\.\w+$", email):
        return False, "Enter a valid email address."
    if not re.match(r"^[6-9]\d{9}$", phone):
        return False, "Enter a valid 10-digit Indian phone number starting with 6, 7, 8, or 9."
    
    pwd_pattern = r"^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]{8,}$"
    if not re.match(pwd_pattern, password):
        return False, "Password must be at least 8 chars long and contain 1 uppercase, 1 lowercase, 1 digit, and 1 special char."
    
    return True, ""

def register_user(full_name, email, phone, password):
    conn = get_db_connection()
    if not conn:
        return False, "Database connection failed."
    try:
        cursor = conn.cursor()
        hashed = hash_password(password)
        query = "INSERT INTO users (full_name, email, phone, password_hash) VALUES (%s, %s, %s, %s)"
        cursor.execute(query, (full_name, email, phone, hashed))
        conn.commit()
        return True, "Registration successful! Please proceed to login."
    except mysql.connector.Error as err:
        if err.errno == 1062:
            return False, "Email or Phone number is already registered."
        return False, f"Database error: {err}"
    finally:
        conn.close()

def authenticate_user(login_identifier, password):
    conn = get_db_connection()
    if not conn:
        return None, "Database connection failed."
    try:
        cursor = conn.cursor(dictionary=True)
        query = "SELECT * FROM users WHERE email = %s OR phone = %s"
        cursor.execute(query, (login_identifier, login_identifier))
        user = cursor.fetchone()
        
        if user and check_password(password, user['password_hash']):
            if not user['is_active']:
                return None, "Account is disabled."
            update_q = "UPDATE users SET last_login = %s WHERE id = %s"
            cursor.execute(update_q, (datetime.datetime.now(), user['id']))
            conn.commit()
            return user, "Success"
        else:
            return None, "Invalid email/phone or password."
    finally:
        conn.close()

# -------------------------------------------------------------
# 3. Load ML Model, Skill Normalizer & PDF Extraction Engine
# -------------------------------------------------------------
@st.cache_resource
def load_model_and_data():
    """Loads the pre-trained model and the dataset strictly for role selection."""
    model = joblib.load('resume_model.pkl')
    df = pd.read_csv('resume_dataset.csv')
    return model, df

#Mapping of variations & acronyms to correct skill forms
SKILL_SYNONYMS = {
    "oops": "oop",
    "object oriented programming": "oop",
    "object oriented concepts": "oop",
    "object oriented": "oop",
    "dsa": "data structures",
    "ds": "data structures",
    "data structure": "data structures",
    "data structures and algorithms": "data structures",
    "data structures & algorithms": "data structures",
    "algorithms": "dsa",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "k8s": "kubernetes",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "ai": "artificial intelligence",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "powerbi": "power bi",
    "pbi": "power bi",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "tf": "tensorflow",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node",
    "node.js": "node",
    "expressjs": "express",
    "express.js": "express",
    "vuejs": "vue",
    "vue.js": "vue",
    "angularjs": "angular",
    "aws cloud": "aws",
    "amazon web services": "aws",
    "gcp cloud": "gcp",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
    "ms azure": "azure",
    "microsoft azure": "azure",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "continuous integration": "ci/cd",
    "pen testing": "penetration testing",
    "pentesting": "penetration testing",
    "cpp" : "c++",
    "c plus plus" : "c++"
}

ROLE_SKILLS_MAP = {
    "Software Engineer": ["c++", "java", "python", "oop", "dsa", "git", "sql", "data structures"],
    "Frontend Developer": ["html", "css", "javascript", "react", "vue", "angular", "typescript", "tailwind", "bootstrap", "frontend"],
    "Backend Developer": ["node", "express", "python", "django", "java", "spring", "sql", "mongodb", "postgresql", "backend", "api"],
    "Data Scientist": ["python", "r", "machine learning", "deep learning", "sql", "pandas", "numpy", "statistics", "scikit-learn", "data science"],
    "Data Analytics": ["sql", "excel", "tableau", "power bi", "python", "data analysis", "statistics", "visualization"],
    "ML Engineer": ["python", "pytorch", "tensorflow", "machine learning", "deep learning", "mlops", "scikit-learn", "nlp", "computer vision"],
    "DevOps Engineer": ["docker", "kubernetes", "aws", "ci/cd", "linux", "terraform", "bash", "jenkins", "ansible"],
    "Cloud Engineer": ["aws", "azure", "gcp", "cloud", "terraform", "networking", "iam", "vpc"],
    "Cybersecurity Analyst": ["networking", "cybersecurity", "firewalls", "penetration testing", "siem", "wireshark", "security"]
}

def normalize_skill(skill_str):
    """Cleans and standardizes acronyms/synonyms to base skill strings."""
    cleaned = skill_str.strip().lower()
    cleaned = re.sub(r'[\._]', ' ', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return SKILL_SYNONYMS.get(cleaned, cleaned)

def extract_text_from_pdf(file):
    try:
        with pdfplumber.open(file) as pdf:
            text = ""
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
            return text
    except Exception:
        return ""

def extract_candidate_name(raw_text, fallback_filename):
    lines = [line.strip() for line in raw_text.split('\n') if line.strip()]
    if lines:
        first_line = lines[0]
        if len(first_line.split()) <= 4 and re.match(r'^[A-Za-z\s\.\-]+$', first_line):
            return first_line.title()
    return fallback_filename.replace(".pdf", "").replace("_", " ").title()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def parse_experience(raw_text):
    matches = re.findall(r'(\d+)\s*(?:\+|\b)\s*(?:years?|yrs?|yr)', raw_text.lower())
    if matches:
        extracted_years = [int(m) for m in matches if int(m) <= 40]
        if extracted_years:
            return max(extracted_years)
    years_found = re.findall(r'\b(20[0-2][0-9]|19[8-9][0-9])\b', raw_text)
    if len(years_found) >= 2:
        sorted_years = sorted([int(y) for y in years_found])
        calculated_exp = sorted_years[-1] - sorted_years[0]
        if 0 < calculated_exp <= 40:
            return calculated_exp
    return 0

def parse_project_count(raw_text):
    matches = re.findall(r'\bproject\b|\bprojects\b', raw_text.lower())
    return max(len(matches), 1)

def calculate_skill_match(cleaned_text, target_role, custom_skills_str):
    expected_skills = [normalize_skill(s) for s in ROLE_SKILLS_MAP.get(target_role, [])]
    if custom_skills_str.strip():
        user_skills = [normalize_skill(s) for s in custom_skills_str.split(',') if s.strip()]
        expected_skills = list(set(expected_skills + user_skills))
    
    if not expected_skills:
        return 50.0
    
    # Invert synonym map for bi-directional resume matching
    matched_count = 0
    for skill in expected_skills:
        pattern_candidates = {skill}
        for syn, canonical in SKILL_SYNONYMS.items():
            if canonical == skill or syn == skill:
                pattern_candidates.add(syn)
                pattern_candidates.add(canonical)
        
        regex_patterns = [r'\b' + re.escape(cand) + r'\b' for cand in pattern_candidates]
        combined_pattern = '|'.join(regex_patterns)
        
        if re.search(combined_pattern, cleaned_text):
            matched_count += 1
            
    return np.round((matched_count / len(expected_skills)) * 100, 1)

# -------------------------------------------------------------
# 4. State & Session Management
# -------------------------------------------------------------
if 'user' not in st.session_state:
    st.session_state.user = None
if 'last_activity' not in st.session_state:
    st.session_state.last_activity = time.time()
if 'auth_page' not in st.session_state:
    st.session_state.auth_page = 'login'

# Inactivity Timeout (30 mins = 1800s)
if st.session_state.user:
    if time.time() - st.session_state.last_activity > 1800:
        st.session_state.user = None
        st.warning("Session expired due to inactivity. Please log in again.")
    else:
        st.session_state.last_activity = time.time()

# -------------------------------------------------------------
# 5. Auth Views (Login & Register - Centered with Live Validation)
# -------------------------------------------------------------
def render_login_page():
    st.markdown("<div style='height: 50px;'></div>", unsafe_allow_html=True)
    
    c1, c2, c3 = st.columns([1, 1.8, 1])
    with c2:
        st.markdown("<h2 style='text-align: center;'><i class='fas fa-lock'></i> Login Page</h2>", unsafe_allow_html=True)
        
        st.markdown("<span class='field-label'><i class='fas fa-envelope'></i> Email or Phone Number</span>", unsafe_allow_html=True)
        identifier = st.text_input("Email or Phone Number", label_visibility="collapsed", key="login_id")
        
        st.markdown("<span class='field-label'><i class='fas fa-key'></i> Password</span>", unsafe_allow_html=True)
        password = st.text_input("Password", type="password", label_visibility="collapsed", key="login_pwd")
        
        st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
        col_btn, col_link = st.columns([1, 1])
        with col_btn:
            if st.button("Sign In", use_container_width=True):
                if not identifier or not password:
                    st.error("Please enter both credentials.")
                else:
                    user, msg = authenticate_user(identifier, password)
                    if user:
                        st.session_state.user = user
                        st.session_state.last_activity = time.time()
                        st.success("Login successful!")
                        st.rerun()
                    else:
                        st.error(msg)
        with col_link:
            if st.button("Create Account", use_container_width=True):
                st.session_state.auth_page = 'register'
                st.rerun()

def render_register_page():
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
    
    c1, c2, c3 = st.columns([1, 1.8, 1])
    with c2:
        st.markdown("<h2 style='text-align: center;'><i class='fas fa-user-graduate'></i> Registration Page</h2>", unsafe_allow_html=True)
        
        # 1. Full Name + Live Validation
        st.markdown("<span class='field-label'><i class='fas fa-user'></i> Full Name</span>", unsafe_allow_html=True)
        full_name = st.text_input("Full Name", label_visibility="collapsed", key="reg_name")
        if full_name:
            if not re.match(r"^[A-Za-z\s]{2,}$", full_name):
                st.markdown("<span class='val-err'>❌ Only letters & spaces allowed (min 2 chars).</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span class='val-ok'>✔ Valid Name</span>", unsafe_allow_html=True)

        # 2. Email + Live Validation
        st.markdown("<span class='field-label'><i class='fas fa-envelope'></i> Email Address</span>", unsafe_allow_html=True)
        email = st.text_input("Email Address", label_visibility="collapsed", key="reg_email")
        if email:
            if not re.match(r"^[\w\.-]+@[\w\.-]+\.\w+$", email):
                st.markdown("<span class='val-err'>❌ Invalid email format (e.g. user@domain.com).</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span class='val-ok'>✔ Valid Email</span>", unsafe_allow_html=True)

        # 3. Phone Number + Live Validation
        st.markdown("<span class='field-label'><i class='fas fa-phone'></i> Phone Number (10 digits)</span>", unsafe_allow_html=True)
        phone = st.text_input("Phone Number", label_visibility="collapsed", key="reg_phone")
        if phone:
            if not re.match(r"^[6-9]\d{9}$", phone):
                st.markdown("<span class='val-err'>❌ Must be 10 digits starting with 6, 7, 8, or 9.</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span class='val-ok'>✔ Valid Indian Phone Number</span>", unsafe_allow_html=True)

        # 4. Password + Live Validation
        st.markdown("<span class='field-label'><i class='fas fa-key'></i> Password</span>", unsafe_allow_html=True)
        password = st.text_input("Password", type="password", help="Min 8 chars, 1 uppercase, 1 lowercase, 1 digit, 1 special char", label_visibility="collapsed", key="reg_pwd")
        pwd_pattern = r"^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]{8,}$"
        if password:
            if not re.match(pwd_pattern, password):
                st.markdown("<span class='val-err'>❌ Requires ≥8 chars, 1 uppercase, 1 lowercase, 1 digit, 1 special char (@$!%*?&).</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span class='val-ok'>✔ Strong Password</span>", unsafe_allow_html=True)

        # 5. Confirm Password + Live Validation
        st.markdown("<span class='field-label'><i class='fas fa-lock'></i> Confirm Password</span>", unsafe_allow_html=True)
        confirm_password = st.text_input("Confirm Password", type="password", label_visibility="collapsed", key="reg_cpwd")
        if confirm_password:
            if password != confirm_password:
                st.markdown("<span class='val-err'>❌ Passwords do not match.</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span class='val-ok'>✔ Passwords Match</span>", unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
        terms = st.checkbox("I agree to the Terms & Conditions")

        col_reg, col_back = st.columns([1, 1])
        with col_reg:
            if st.button("Register", use_container_width=True):
                if not terms:
                    st.error("Please agree to the Terms & Conditions.")
                elif password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    valid, msg = validate_user_input(full_name, email, phone, password)
                    if not valid:
                        st.error(msg)
                    else:
                        success, reg_msg = register_user(full_name, email, phone, password)
                        if success:
                            st.success(reg_msg)
                            st.session_state.auth_page = 'login'
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error(reg_msg)
        with col_back:
            if st.button("Already registered? Login", use_container_width=True):
                st.session_state.auth_page = 'login'
                st.rerun()

if not st.session_state.user:
    if st.session_state.auth_page == 'login':
        render_login_page()
    else:
        render_register_page()
    st.stop()

# -------------------------------------------------------------
# 6. Main Dashboard Application (Logged In)
# -------------------------------------------------------------
try:
    model, training_df = load_model_and_data()
except Exception as e:
    st.error(f"Error loading model or data: {e}. Please ensure 'resume_model.pkl' and 'resume_dataset.csv' exist.")
    st.stop()

# Sidebar Setup
user = st.session_state.user
initials = "".join([part[0].upper() for part in user['full_name'].split()[:2]])

st.sidebar.markdown(
    f"""
    <div style='display: flex; align-items: center; margin-bottom: 20px;'>
        <div style='width:40px; height:40px; background:#4A6FA5; color:white; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:bold; margin-right:10px;'>{initials}</div>
        <div>
            <strong style='font-size: 15px; color: #1A202C;'>{user['full_name']}</strong><br/>
            <span style='font-size: 12px; color: #718096;'>{user['email']}</span>
        </div>
    </div>
    """, 
    unsafe_allow_html=True
)

if st.sidebar.button("Logout", use_container_width=True):
    st.session_state.user = None
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.header("Target Requirements")

role_options = sorted(training_df['Job Role'].unique().tolist())
selected_job_role = st.sidebar.selectbox("Select Target Job Role:", role_options)
custom_skills = st.sidebar.text_input("Custom Skills (Comma Separated):", placeholder="e.g. oops, PyTorch, SQL, AWS")
min_experience = st.sidebar.slider("Minimum Experience (Years):", 0, 15, 2)
min_skill_threshold = st.sidebar.slider("Minimum Skill Match Threshold (%):", 10, 100, 50)

# Main Screen Body
st.title("AI Resume Screener & Candidate Ranker")
st.markdown("Upload candidate PDF resumes, set target criteria, and calculate eligibility and rankings.")

st.subheader("1. Upload Candidate Resumes (PDF)")
uploaded_pdfs = st.file_uploader("Upload multiple PDF resumes:", type=["pdf"], accept_multiple_files=True)
st.markdown("---")

if st.button("Predict & Rank Candidates", type="primary", use_container_width=True):
    if not uploaded_pdfs:
        st.warning("Please upload at least one PDF resume before clicking Predict.")
    else:
        candidate_records = []
        progress_bar = st.progress(0)
        
        for idx, pdf_file in enumerate(uploaded_pdfs):
            raw_text = extract_text_from_pdf(pdf_file)
            cleaned_resume = clean_text(raw_text)
            candidate_name = extract_candidate_name(raw_text, pdf_file.name)
            exp_years = parse_experience(raw_text)
            projects = parse_project_count(raw_text)
            skill_match_pct = calculate_skill_match(cleaned_resume, selected_job_role, custom_skills)
            
            candidate_records.append({
                "Candidate Name": candidate_name,
                "Job Role": selected_job_role,
                "Raw_Text": raw_text,
                "Combined_Text": cleaned_resume,
                "Experience (Years)": exp_years,
                "Projects Count": projects,
                "Skill Match (%)": skill_match_pct
            })
            progress_bar.progress((idx + 1) / len(uploaded_pdfs))

        if candidate_records:
            pdf_df = pd.DataFrame(candidate_records)
            
            X_test = pdf_df[['Combined_Text', 'Experience (Years)', 'Projects Count']]
            pred_probs = model.predict_proba(X_test)
            hire_class_idx = list(model.named_steps['classifier'].classes_).index(2)
            raw_ml_scores = np.round(pred_probs[:, hire_class_idx] * 100, 2)
            
            pdf_df['Prediction Score (%)'] = np.round((raw_ml_scores * 0.6) + (pdf_df['Skill Match (%)'] * 0.4), 2)

            def evaluate_eligibility(row):
                exp_ok = row['Experience (Years)'] >= min_experience
                skill_ok = row['Skill Match (%)'] >= min_skill_threshold
                if exp_ok and skill_ok:
                    return "Eligible"
                elif not skill_ok:
                    return "Irrelevant Skills"
                else:
                    return "Below Min Experience"

            pdf_df['Status'] = pdf_df.apply(evaluate_eligibility, axis=1)
            ranked_df = pdf_df.sort_values(by='Prediction Score (%)', ascending=False).reset_index(drop=True)
            ranked_df['Rank'] = ranked_df.index + 1

            # Summary Metrics
            st.markdown(f"#### 2. Ranking Results for **{selected_job_role}**")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Candidates", len(ranked_df))
            m2.metric("Target Job Role", selected_job_role)
            m3.metric("Top Score", f"{ranked_df['Prediction Score (%)'].max()}%")
            m4.metric("Eligible Candidates", len(ranked_df[ranked_df['Status'] == 'Eligible']))

            # Plotly Visualization
            st.markdown("---")
            st.markdown("#### 3. Candidate Ranking Chart")
            color_map = {'Eligible': '#48BB78', 'Irrelevant Skills': '#FC8181', 'Below Min Experience': '#ED8936'}
            fig = px.bar(
                ranked_df,
                x='Candidate Name',
                y='Prediction Score (%)',
                color='Status',
                color_discrete_map=color_map,
                hover_data=['Skill Match (%)', 'Experience (Years)', 'Projects Count'],
                text='Prediction Score (%)',
                title=f"Rankings and Eligibility for {selected_job_role}"
            )
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

            # Results Dataframe
            st.markdown("#### 4. Ranked Candidates Table")
            display_columns = ['Rank', 'Candidate Name', 'Job Role', 'Prediction Score (%)', 'Skill Match (%)', 'Experience (Years)', 'Projects Count', 'Status']
            st.dataframe(ranked_df[display_columns].style.background_gradient(cmap='Greens', subset=['Prediction Score (%)']), use_container_width=True)

            # CSV Download
            csv_data = ranked_df[display_columns].to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Candidate Rankings (CSV)",
                data=csv_data,
                file_name=f"rankings_{selected_job_role.lower().replace(' ', '_')}_{int(time.time())}.csv",
                mime="text/csv"
            )