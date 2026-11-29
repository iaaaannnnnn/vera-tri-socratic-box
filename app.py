import os
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# Optional File Parsing & OpenAI Dependencies
# ---------------------------------------------------------
try:
    import pypdf
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

try:
    import docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


# ---------------------------------------------------------
# UI Translation Dictionary (EN / ID / JV)
# ---------------------------------------------------------
TRANSLATIONS = {
    "English": {
        "title": "Socratic Box | VERA-TRI",
        "subtitle": "Material-grounded, cynicism-driven AI engine for curriculum integrity & critical thinking",
        "role_label": "Operational Role",
        "role_student": "Student Mode (Socratic Sandbox)",
        "role_teacher": "Teacher Mode (Protected Portal)",
        "theme_label": "App Theme",
        "lang_label": "Interface Language",
        "tab_sandbox": "📝 Socratic Sandbox",
        "tab_verify": "📄 Written Authenticity Check",
        "mat_header": "1. Grounding Material (Mandatory Scope)",
        "mat_caption": "Upload or paste learning resources. Evaluation is strictly confined to this scope.",
        "mat_uploader": "Upload Reference Material (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "mat_placeholder": "Mandatory: Upload file above or paste study material to constrain AI evaluation...",
        "sub_header": "2. Student Submission",
        "sub_caption": "Submit your question or proposed answer for cold, diagnostic feedback.",
        "sub_uploader": "Upload Submission File (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "sub_placeholder": "Type your answer, essay response, or question here...",
        "btn_evaluate": "Submit for Socratic Verdict",
        "verdict_title": "### Socratic Box Response",
        "err_no_mat": "Error: Learning material is mandatory to establish contextual boundaries.",
        "err_no_sub": "Please enter your submission before evaluating.",
        "verify_header": "Text Authenticity Validation Engine",
        "verify_desc": "Compare full written work against a short summary using TF-IDF Cosine Similarity.",
        "orig_step": "Step 1: Original Written Work",
        "orig_placeholder": "Paste or upload complete written assignment...",
        "sum_step": "Step 2: Written Summary",
        "sum_placeholder": "Type a concise summary of your work...",
        "btn_verify": "Validate Coherence Score",
        "ver_pass": "✅ VERIFICATION PASSED: Coherence threshold met (Score ≥ 0.40). Assignment authenticated.",
        "ver_fail": "❌ VERIFICATION FAILED: Low semantic alignment (Score < 0.40). Remaining attempts: ",
        "ver_warn": "⚠️ FORMAL WARNING: Potential AI-assisted plagiarism flagged. Assignment voided (Score: 0).",
        "teacher_title": "Teacher Portal — Collaborative Thinking Partner",
        "teacher_sub": "Confidential tool to analyze assignment vulnerability, plan lessons, and design tasks.",
        "pwd_title": "🔒 Educator Authentication Required",
        "pwd_label": "Enter Confidential Teacher Password:",
        "btn_login": "Unlock Teacher Portal",
        "err_pwd": "Invalid password.",
        "teacher_option_label": "Select Operational Feature",
        "teacher_opt1": "Lesson Planning Suggestions",
        "teacher_opt2": "Analysis of Assignments (AI Vulnerability Audit)",
        "teacher_opt3": "Ideas for Creative Tasks (Higher-Order Thinking)",
        "btn_teacher_run": "Run Teacher Analysis",
        "teacher_out_header": "### Educator Advisory Output",
        "ai_key_label": "OpenAI API Key (Optional)",
        "badge_authenticated": "🔒 Authenticated as Educator",
        "btn_logout": "Logout"
    },
    "Indonesian": {
        "title": "Socratic Box | VERA-TRI",
        "subtitle": "Mesin AI berbasis materi dan bernada sinis untuk integritas kurikulum & berpikir kritis",
        "role_label": "Peran Operasional",
        "role_student": "Mode Siswa (Socratic Sandbox)",
        "role_teacher": "Mode Guru (Portal Terproteksi)",
        "theme_label": "Tema Tampilan",
        "lang_label": "Bahasa Antarmuka",
        "tab_sandbox": "📝 Socratic Sandbox",
        "tab_verify": "📄 Uji Otentisitas Teks",
        "mat_header": "1. Materi Pembelajaran (Batas Konteks Wajib)",
        "mat_caption": "Unggah atau tempel materi. Evaluasi dibatasi secara ketat pada batasan ini.",
        "mat_uploader": "Unggah Berkas Referensi (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "mat_placeholder": "Wajib: Unggah berkas atau tempel materi untuk membatasi ruang lingkup AI...",
        "sub_header": "2. Jawaban / Pertanyaan Siswa",
        "sub_caption": "Kirimkan jawaban atau pertanyaan Anda untuk mendapatkan evaluasi yang tegas.",
        "sub_uploader": "Unggah Berkas Jawaban (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "sub_placeholder": "Tuliskan jawaban, esai, atau pertanyaan Anda di sini...",
        "btn_evaluate": "Kirim untuk Evaluasi Sokratik",
        "verdict_title": "### Hasil Evaluasi Socratic Box",
        "err_no_mat": "Kesalahan: Materi pembelajaran wajib diisi untuk menentukan batas konteks.",
        "err_no_sub": "Mohon masukkan jawaban atau pertanyaan Anda sebelum melakukan evaluasi.",
        "verify_header": "Mesin Validasi Otentisitas Teks",
        "verify_desc": "Bandingkan karya tulis lengkap dengan ringkasan menggunakan TF-IDF Cosine Similarity.",
        "orig_step": "Langkah 1: Karya Tulis Asli",
        "orig_placeholder": "Tempel atau unggah dokumen tugas lengkap...",
        "sum_step": "Langkah 2: Ringkasan Tertulis",
        "sum_placeholder": "Tuliskan ringkasan singkat dari pekerjaan Anda...",
        "btn_verify": "Uji Skor Koherensi",
        "ver_pass": "✅ VERIFIKASI BERHASIL: Ambang batas koherensi terpenuhi (Skor ≥ 0,40). Tugas terautentikasi.",
        "ver_fail": "❌ VERIFIKASI GAGAL: Keselarasan semantik rendah (Skor < 0,40). Sisa percobaan: ",
        "ver_warn": "⚠️ PERINGATAN RESMI: Terdeteksi potensi plagiarisme AI. Tugas dibatalkan (Skor: 0).",
        "teacher_title": "Portal Guru — Mitra Berpikir Kolaboratif",
        "teacher_sub": "Alat rahasia untuk menganalisis kerentanan tugas, merancang modul, dan tugas kreatif.",
        "pwd_title": "🔒 Otentikasi Pendidik Diperlukan",
        "pwd_label": "Masukkan Kata Sandi Rahasia Guru:",
        "btn_login": "Buka Portal Guru",
        "err_pwd": "Kata sandi salah.",
        "teacher_option_label": "Pilih Fitur Operasional",
        "teacher_opt1": "Saran Perencanaan Pembelajaran",
        "teacher_opt2": "Analisis Tugas (Audit Kerentanan AI)",
        "teacher_opt3": "Ide Tugas Kreatif (Berpikir Tingkat Tinggi / HOTS)",
        "btn_teacher_run": "Jalankan Analisis Guru",
        "teacher_out_header": "### Hasil Rekomendasi Pendidik",
        "ai_key_label": "Kunci API OpenAI (Opsional)",
        "badge_authenticated": "🔒 Terautentikasi sebagai Pendidik",
        "btn_logout": "Keluar"
    },
    "Javanese": {
        "title": "Socratic Box | VERA-TRI",
        "subtitle": "Mesin AI adhedhasar materi lan sipat sinis kanggo integritas kurikulum & mikir kritis",
        "role_label": "Peran Operasional",
        "role_student": "Mode Siswa (Socratic Sandbox)",
        "role_teacher": "Mode Guru (Portal Kunci)",
        "theme_label": "Tema Tampilan",
        "lang_label": "Basa Antarmuka",
        "tab_sandbox": "📝 Socratic Sandbox",
        "tab_verify": "📄 Uji Otentisitas Teks",
        "mat_header": "1. Materi Piwulangan (Wajib Dadi Watesan)",
        "mat_caption": "Unggah utawa tempel materi. Evaluasi dibatesi kanthi kenceng ing watesan iki.",
        "mat_uploader": "Unggah Berkas Referensi (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "mat_placeholder": "Wajib: Unggah berkas utawa tempel materi kanggo mbatesi ruang lingkup AI...",
        "sub_header": "2. Wangsulan / Pitakon Siswa",
        "sub_caption": "Kirim wangsulan utawa pitakon sampeyan kanggo nampa evaluasi sing tegas.",
        "sub_uploader": "Unggah Berkas Wangsulan (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "sub_placeholder": "Tulis wangsulan, esai, utawa pitakon sampeyan ing kene...",
        "btn_evaluate": "Kirim kanggo Evaluasi Sokratik",
        "verdict_title": "### Hasil Evaluasi Socratic Box",
        "err_no_mat": "Luput: Materi piwulangan wajib diisi kanggo nemtokake watesan konteks.",
        "err_no_sub": "Nyuwun tulung lebokake wangsulan utawa pitakon sadurunge evaluasi.",
        "verify_header": "Mesin Validasi Otentisitas Teks",
        "verify_desc": "Bandhingake karya tulis lengkap karo ringkesan nganggo TF-IDF Cosine Similarity.",
        "orig_step": "Langkah 1: Karya Tulis Asli",
        "orig_placeholder": "Tempel utawa unggah dokumen tugas lengkap...",
        "sum_step": "Langkah 2: Ringkesan Tertulis",
        "sum_placeholder": "Tulis ringkesan cekak saka gaweyan sampeyan...",
        "btn_verify": "Uji Skor Koherensi",
        "ver_pass": "✅ VERIFIKASI HASIL: Watesan koherensi kasil (Skor ≥ 0,40). Tugas terverifikasi.",
        "ver_fail": "❌ VERIFIKASI LUPUT: Keselarasan semantik cendhek (Skor < 0,40). Sisa nyoba: ",
        "ver_warn": "⚠️ PERINGATAN RESMI: Potensi plagiarisme AI terdeteksi. Tugas dibatalake (Skor: 0).",
        "teacher_title": "Portal Guru — Mitra Mikir Kolaboratif",
        "teacher_sub": "Piranti wadi kanggo nganalisis karentanan tugas lan ngrancang piwulangan kreatif.",
        "pwd_title": "🔒 Otentikasi Pendidik Dipunbutuhake",
        "pwd_label": "Lebokake Sandi Wadi Guru:",
        "btn_login": "Muka Portal Guru",
        "err_pwd": "Sandi wadi salah.",
        "teacher_option_label": "Pilih Fitur Operasional",
        "teacher_opt1": "Saran Perencanaan Piwulangan",
        "teacher_opt2": "Analisis Tugas (Audit Karentanan AI)",
        "teacher_opt3": "Ide Tugas Kreatif (Mikir Tingkat Tinggi / HOTS)",
        "btn_teacher_run": "Jalanake Analisis Guru",
        "teacher_out_header": "### Hasil Rekomendasi Pendidik",
        "ai_key_label": "Kunci API OpenAI (Opsional)",
        "badge_authenticated": "🔒 Terautentikasi minangka Pendidik",
        "btn_logout": "Metu"
    }
}


# ---------------------------------------------------------
# Helper Function: File Text Extractor
# ---------------------------------------------------------
def read_uploaded_file(uploaded_file) -> str:
    """Extracts text content from .txt, .md, .pdf, .docx, .xlsx, and .csv files."""
    if uploaded_file is None:
        return ""

    file_name = uploaded_file.name.lower()
    
    if file_name.endswith((".txt", ".md")):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    
    elif file_name.endswith(".pdf"):
        if not HAS_PYPDF:
            st.warning("⚠️ `pypdf` missing. Install via `pip install pypdf` to parse PDFs.")
            return ""
        try:
            pdf_reader = pypdf.PdfReader(uploaded_file)
            text = ""
            for page in pdf_reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
            return text.strip()
        except Exception as e:
            st.error(f"Error reading PDF: {e}")
            return ""

    elif file_name.endswith(".docx"):
        if not HAS_DOCX:
            st.warning("⚠️ `python-docx` missing. Install via `pip install python-docx` to parse Word docs.")
            return ""
        try:
            doc = docx.Document(uploaded_file)
            full_text = [para.text for para in doc.paragraphs if para.text.strip()]
            return "\n".join(full_text)
        except Exception as e:
            st.error(f"Error reading Word document: {e}")
            return ""

    elif file_name.endswith((".xlsx", ".csv")):
        if not HAS_PANDAS:
            st.warning("⚠️ `pandas` missing. Install via `pip install pandas openpyxl` to parse spreadsheets.")
            return ""
        try:
            if file_name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            return df.to_string(index=False)
        except Exception as e:
            st.error(f"Error reading spreadsheet: {e}")
            return ""

    else:
        st.error("Unsupported file format.")
        return ""


# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="VERA-TRI | Socratic Box",
    page_icon="🛡️",
    layout="wide"
)

# Initialize Theme & Language States
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "🌙 Dark Mode"
if "selected_lang" not in st.session_state:
    st.session_state.selected_lang = "English"
if "teacher_authenticated" not in st.session_state:
    st.session_state.teacher_authenticated = False
if "auth_attempts" not in st.session_state:
    st.session_state.auth_attempts = 0


# ---------------------------------------------------------
# Modern CSS Stylesheet Injection (Dynamic Dark/Light Mode)
# ---------------------------------------------------------
is_dark = st.session_state.theme_mode == "🌙 Dark Mode"

bg_color = "#0F172A" if is_dark else "#F8FAFC"
card_bg = "rgba(30, 41, 59, 0.75)" if is_dark else "rgba(255, 255, 255, 0.85)"
border_color = "rgba(255, 255, 255, 0.12)" if is_dark else "rgba(0, 0, 0, 0.08)"
text_color = "#F8FAFC" if is_dark else "#0F172A"
sub_text_color = "#94A3B8" if is_dark else "#64748B"
accent_gradient = "linear-gradient(135deg, #6366F1 0%, #A855F7 100%)"
glow_effect = "0 8px 32px 0 rgba(99, 102, 241, 0.25)" if is_dark else "0 8px 32px 0 rgba(99, 102, 241, 0.12)"

st.markdown(f"""
    <style>
    /* Global Container Adjustments */
    .stApp {{
        background-color: {bg_color} !important;
        color: {text_color} !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    
    /* Modern Header Styling */
    .hero-title {{
        font-size: 2.6rem;
        font-weight: 800;
        background: {accent_gradient};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        letter-spacing: -0.02em;
    }}
    .hero-subtitle {{
        font-size: 1.05rem;
        color: {sub_text_color};
        margin-bottom: 2rem;
        font-weight: 400;
    }}
    
    /* Card Glassmorphism Containers */
    div[data-testid="stVerticalBlock"] > div.element-container {{
        transition: transform 0.2s ease;
    }}
    
    /* Primary & Action Buttons */
    .stButton > button {{
        background: {accent_gradient} !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.65rem 1.6rem !important;
        font-weight: 600 !important;
        box-shadow: {glow_effect} !important;
        transition: all 0.3s ease !important;
    }}
    .stButton > button:hover {{
        transform: translateY(-2px);
        opacity: 0.95;
    }}
    
    /* Input Fields & Textareas */
    .stTextArea textarea, .stTextInput input {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border: 1px solid {border_color} !important;
        border-radius: 12px !important;
        backdrop-filter: blur(10px);
    }}
    .stTextArea textarea:focus, .stTextInput input:focus {{
        border-color: #A855F7 !important;
        box-shadow: 0 0 0 2px rgba(168, 85, 247, 0.2) !important;
    }}
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {{
        background-color: {card_bg} !important;
        border-right: 1px solid {border_color} !important;
    }}
    
    /* Custom Info & Verdict Boxes */
    .stAlert {{
        background-color: {card_bg} !important;
        border: 1px solid {border_color} !important;
        border-radius: 12px !important;
        color: {text_color} !important;
    }}
    </style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Sidebar Configuration & Language Switcher
# ---------------------------------------------------------
st.sidebar.title("🛡️ VERA-TRI Platform")
st.sidebar.caption("Socratic Box & Curriculum Shielding")

# Theme Switcher
theme_choice = st.sidebar.radio(
    "🎨 " + TRANSLATIONS[st.session_state.selected_lang]["theme_label"],
    ["🌙 Dark Mode", "☀️ Light Mode"],
    index=0 if is_dark else 1
)
if theme_choice != st.session_state.theme_mode:
    st.session_state.theme_mode = theme_choice
    st.rerun()

# Language Switcher (Triggers instant interface update)
lang_choice = st.sidebar.selectbox(
    "🌐 " + TRANSLATIONS[st.session_state.selected_lang]["lang_label"],
    ["English", "Indonesian", "Javanese"],
    index=["English", "Indonesian", "Javanese"].index(st.session_state.selected_lang)
)
if lang_choice != st.session_state.selected_lang:
    st.session_state.selected_lang = lang_choice
    st.rerun()

# Active Language Dictionary
t = TRANSLATIONS[st.session_state.selected_lang]

# Role Switcher
role_choice = st.sidebar.radio(
    "⚙️ " + t["role_label"],
    [t["role_student"], t["role_teacher"]]
)

api_key_input = st.sidebar.text_input(t["ai_key_label"], type="password")


# ---------------------------------------------------------
# Core Engines (Multilingual Socratic Sandbox & Verification)
# ---------------------------------------------------------
class SocraticSandboxEngine:
    def __init__(self, api_key: str = None, language: str = "English"):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.client = OpenAI(api_key=self.api_key) if (HAS_OPENAI and self.api_key) else None
        self.language = language

        lang_map = {
            "English": "Respond strictly in English.",
            "Indonesian": "Jawablah seluruhnya dalam Bahasa Indonesia yang lugas dan baku.",
            "Javanese": "Wangsulana kabeh ing Basa Jawa ingkang trep (Krama/Ngoko lugu)."
        }

        self.student_system_prompt = (
            f"You are the Socratic Box AI Evaluator under VERA-TRI framework. Follow 5 rules:\n"
            f"1. Material-grounded: Judge strictly using uploaded resources. Trace every verdict to this text.\n"
            f"2. Minimal feedback: Give ONLY a clear verdict ('Correct'/'Incorrect', 'Benar'/'Salah', or 'Bener'/'Luput') and a tiny hint. NEVER supply the answer or complete solution.\n"
            f"3. Honest uncertainty: Explicitly admit when material is insufficient rather than guessing.\n"
            f"4. Independent learning: Help students discover mistakes instead of correcting them.\n"
            f"5. Cynical personality: Brief, neutral, cold, and unencouraging.\n"
            f"LANGUAGE REQUIREMENT: {lang_map.get(language, 'Respond in English.')}"
        )

        self.teacher_system_prompt = (
            f"You are the Socratic Box Teacher Assistant — a collaborative thinking partner for educators.\n"
            f"Help teachers refine assessment strategies, analyze AI vulnerability in questions, "
            f"suggest higher-order tasks, and design effective lesson plans.\n"
            f"LANGUAGE REQUIREMENT: {lang_map.get(language, 'Respond in English.')}"
        )

    def evaluate_student(self, material: str, submission: str) -> str:
        if not self.client:
            mock_responses = {
                "English": "**VERDICT: Incorrect**\n\n*Hint:* Re-read Section 2 of your uploaded material. Focus on core variable definitions.",
                "Indonesian": "**VONIS: Salah**\n\n*Petunjuk:* Baca kembali Bagian 2 dari materi Anda. Perhatikan definisi variabel utama.",
                "Javanese": "**VONIS: Salah**\n\n*Pituduh:* Waca maneh perangan kaping 2. Gatekna babagan variabel utama."
            }
            return mock_responses.get(self.language, mock_responses["English"])

        combined_prompt = f"--- MATERIAL ---\n{material}\n\n--- SUBMISSION ---\n{submission}"
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": self.student_system_prompt},
                {"role": "user", "content": combined_prompt}
            ],
            temperature=0.1
        )
        return response.choices[0].message.content

    def assist_teacher(self, mode_key: str, content: str) -> str:
        if not self.client:
            return f"**[Advisory Analysis Completed]**\n\nThe prompt requires local context integration and multi-step observational reasoning to prevent direct AI copy-pasting."

        user_prompt = f"Feature Mode: {mode_key}\nContent for analysis:\n{content}"
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": self.teacher_system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3
        )
        return response.choices[0].message.content


class AuthenticityVerifier:
    def __init__(self, threshold: float = 0.40):
        self.threshold = threshold

    @staticmethod
    def compute_similarity(text_a: str, text_b: str, language: str = "English") -> float:
        if not text_a.strip() or not text_b.strip():
            return 0.0
        stop_setting = 'english' if language == "English" else None
        vectorizer = TfidfVectorizer(stop_words=stop_setting)
        tfidf = vectorizer.fit_transform([text_a, text_b])
        return float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])


engine = SocraticSandboxEngine(api_key=api_key_input, language=st.session_state.selected_lang)
verifier = AuthenticityVerifier(threshold=0.40)


# ---------------------------------------------------------
# STUDENT MODE INTERFACE
# ---------------------------------------------------------
if role_choice == t["role_student"]:
    st.markdown(f'<div class="hero-title">{t["title"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-subtitle">{t["subtitle"]}</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs([t["tab_sandbox"], t["tab_verify"]])

    with tab1:
        st.subheader(t["mat_header"])
        st.caption(t["mat_caption"])
        
        mat_file = st.file_uploader(t["mat_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="stu_mat")
        mat_text = read_uploaded_file(mat_file) if mat_file else ""

        learning_material = st.text_area(
            "Materi / Reference Text:",
            value=mat_text,
            height=150,
            placeholder=t["mat_placeholder"]
        )

        st.subheader(t["sub_header"])
        st.caption(t["sub_caption"])
        
        sub_file = st.file_uploader(t["sub_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="stu_sub")
        sub_text = read_uploaded_file(sub_file) if sub_file else ""

        student_submission = st.text_area(
            "Jawaban / Submission Text:",
            value=sub_text,
            height=120,
            placeholder=t["sub_placeholder"]
        )

        if st.button(t["btn_evaluate"], type="primary"):
            if not learning_material.strip():
                st.error(t["err_no_mat"])
            elif not student_submission.strip():
                st.warning(t["err_no_sub"])
            else:
                with st.spinner("Evaluating against material bounds..."):
                    result = engine.evaluate_student(learning_material, student_submission)
                    st.markdown(t["verdict_title"])
                    st.info(result)

    with tab2:
        st.subheader(t["verify_header"])
        st.write(t["verify_desc"])

        st.markdown(f"#### {t['orig_step']}")
        orig_file = st.file_uploader(t["mat_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="ver_orig")
        orig_text = read_uploaded_file(orig_file) if orig_file else ""
        
        original_doc = st.text_area("Original Text:", value=orig_text, height=130, placeholder=t["orig_placeholder"])

        st.markdown(f"#### {t['sum_step']}")
        sum_file = st.file_uploader(t["sub_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="ver_sum")
        sum_text = read_uploaded_file(sum_file) if sum_file else ""

        summary_doc = st.text_area("Summary Text:", value=sum_text, height=100, placeholder=t["sum_placeholder"])

        if st.button(t["btn_verify"]):
            if not original_doc.strip() or not summary_doc.strip():
                st.error("Both fields are required.")
            else:
                score = verifier.compute_similarity(original_doc, summary_doc, language=st.session_state.selected_lang)
                st.markdown(f"#### Cosine Similarity Score ({st.session_state.selected_lang}): **{score:.4f}**")
                
                if score >= 0.40:
                    st.success(t["ver_pass"])
                else:
                    st.session_state.auth_attempts += 1
                    remaining = 3 - st.session_state.auth_attempts
                    st.error(f"{t['ver_fail']}{remaining}")
                    
                    if st.session_state.auth_attempts >= 3:
                        st.error(t["ver_warn"])


# ---------------------------------------------------------
# TEACHER MODE INTERFACE (PASSWORD-PROTECTED)
# ---------------------------------------------------------
else:
    st.markdown(f'<div class="hero-title">{t["teacher_title"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-subtitle">{t["teacher_sub"]}</div>', unsafe_allow_html=True)

    if not st.session_state.teacher_authenticated:
        st.subheader(t["pwd_title"])
        pwd = st.text_input(t["pwd_label"], type="password")
        if st.button(t["btn_login"]):
            if pwd == "veratri2026":
                st.session_state.teacher_authenticated = True
                st.rerun()
            else:
                st.error(t["err_pwd"])
    else:
        st.success(t["badge_authenticated"])
        if st.button(t["btn_logout"]):
            st.session_state.teacher_authenticated = False
            st.rerun()

        st.divider()

        teacher_option = st.selectbox(
            t["teacher_option_label"],
            [t["teacher_opt1"], t["teacher_opt2"], t["teacher_opt3"]]
        )

        t_file = st.file_uploader(t["mat_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="t_file")
        t_file_text = read_uploaded_file(t_file) if t_file else ""

        teacher_input = st.text_area(
            "Draft Content / Prompt:",
            value=t_file_text,
            height=140,
            placeholder="Paste your assignment question, prompt, or lesson draft here..."
        )

        if st.button(t["btn_teacher_run"], type="primary"):
            if not teacher_input.strip():
                st.warning("Please enter draft content or upload a file.")
            else:
                with st.spinner("Analyzing curriculum strength..."):
                    res = engine.assist_teacher(teacher_option, teacher_input)
                    st.markdown(t["teacher_out_header"])
                    st.info(res)
