import os
import io
import wave
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# Optional File Parsing, Vision, Audio & AI Dependencies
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

try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

try:
    from PIL import Image, ImageOps
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

try:
    import av
    HAS_AV = True
except ImportError:
    HAS_AV = False

try:
    import speech_recognition as sr
    HAS_SR = True
except ImportError:
    HAS_SR = False

try:
    from streamlit_mic_recorder import mic_recorder
    HAS_MIC_RECORDER = True
except ImportError:
    HAS_MIC_RECORDER = False


# ---------------------------------------------------------
# UI Translation Dictionary (EN / ID / JV)
# ---------------------------------------------------------
TRANSLATIONS = {
    "English": {
        "eyebrow": "COLLECTION '26 // @VERA-TRI.SYSTEM",
        "title_prefix": "VERA-TRI",
        "title_italic": "Socratic Box",
        "title_role_pre": "An",
        "title_role_bold": "AI Integrity Engine",
        "title_role_post": "engineered for academic rigor.",
        "subtitle": "Material-grounded, cynicism-driven Socratic evaluation, multimodal OCR & speech coherence verification, and rubric-aligned educator grading.",
        "role_label": "OPERATIONAL MODE",
        "role_student": "Student Sandbox",
        "role_teacher": "Educator Portal",
        "theme_label": "SURFACE MODE",
        "lang_label": "INTERFACE LOCALE",
        "tab_sandbox": "01 // Socratic Sandbox",
        "tab_verify": "02 // Essay-Speech Verification",
        "mat_header": "01 / GROUNDING MATERIAL (MANDATORY SCOPE)",
        "mat_caption": "Upload or paste learning resources. Evaluation is strictly confined to this boundary.",
        "mat_uploader": "Drop Reference File (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "mat_placeholder": "Mandatory: Upload a file above or paste study material here to lock the AI's knowledge boundary...",
        "sub_header": "02 / STUDENT SUBMISSION",
        "sub_caption": "Submit your question or proposed answer for cold, diagnostic feedback.",
        "sub_uploader": "Drop Submission File (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "sub_placeholder": "Type your answer, essay response, or question here...",
        "btn_evaluate": "Execute Socratic Verdict →",
        "btn_demo": "✦ Load Sample Preset",
        "verdict_title": "### [ SYSTEM VERDICT ]",
        "err_no_mat": "Error: Learning material is mandatory to establish contextual boundaries.",
        "err_no_sub": "Please enter your submission before evaluating.",
        "verify_header": "Multimodal Essay-Speech Authenticity Protocol",
        "verify_desc": "Upload your written or photographed assignment, then prove conceptual ownership via a written summary or oral explanation using TF-IDF Cosine Similarity.",
        "orig_step": "01 / ORIGINAL ASSIGNMENT (DOCUMENT OR PHOTO)",
        "orig_uploader": "Upload Assignment (.txt, .md, .pdf, .docx, .xlsx, .csv, .png, .jpg, .jpeg)",
        "photo_mode_label": "PHOTO EXTRACTION PIPELINE",
        "photo_mode_printed": "Printed / Typed (Tesseract OCR)",
        "photo_mode_handwritten": "Handwritten (Gemini Vision AI)",
        "orig_placeholder": "Extracted or pasted complete assignment text (review or edit before validating)...",
        "sum_step": "02 / SUMMARY OR ORAL EXPLANATION",
        "input_mode_label": "VERIFICATION INPUT CHANNEL",
        "input_mode_manual": "Manual Text Input",
        "input_mode_voice": "Voice Recording (Start/Stop)",
        "spoken_lang_label": "SPOKEN LANGUAGE",
        "quiet_room_notice": "🔇 **Quiet Environment Notice:** Record your oral summary in a quiet, noise-free room and speak clearly near your microphone for accurate chunked transcription.",
        "transcribed_label": "Transcribed / Entered Summary (Review before validating):",
        "sum_placeholder": "Type a concise summary of your work or record your voice explanation above...",
        "btn_verify": "Validate Coherence Score →",
        "btn_reset": "↺ Reset Attempts",
        "ver_pass": "✅ AUTHENTICATED: Coherence threshold met (Score ≥ 0.40). Assignment verified.",
        "ver_fail": "❌ REJECTED: Low semantic alignment (Score < 0.40). Remaining attempts: ",
        "ver_warn": "⚠️ FORMAL WARNING: Maximum 3 attempts exceeded. Potential AI-assisted plagiarism flagged — Assignment VOIDED (Score: 0).",
        "teacher_title_1": "Educator",
        "teacher_title_2": "Grading Studio",
        "teacher_sub": "Protected monochrome workspace for automated rubric grading, AI vulnerability audits, and curriculum design.",
        "pwd_title": "🔒 EDUCATOR AUTHENTICATION REQUIRED",
        "pwd_label": "Enter Confidential Access Key:",
        "btn_login": "Unlock Portal →",
        "err_pwd": "Access denied. Hint: veratri2026",
        "teacher_option_label": "SELECT OPERATIONAL MODULE",
        "teacher_opt1": "AI Grading Assistant (Rubric-Based Evaluation)",
        "teacher_opt2": "Assignment Audit (AI Vulnerability Analysis)",
        "teacher_opt3": "Lesson Planning Architecture",
        "teacher_opt4": "Creative HOTS Task Generator",
        "teacher_opt5": "AI Writing Pattern Checker (Stylistic Indicator Analysis)",
        "ai_check_header": "Analyze Student Writing for AI Patterns",
        "ai_check_uploader": "Upload student essay/assignment (.txt, .md, .pdf, .docx, .xlsx, .csv):",
        "ai_check_placeholder": "Paste student text here to check sentence burstiness, generic AI phrasing, and depth...",
        "btn_ai_check": "Run AI Pattern Check →",
        "ai_check_out_header": "### AI Writing Pattern Report",
        "rubric_header": "01 / GRADING RUBRIC & ANSWER KEY (MANDATORY)",
        "rubric_uploader": "Upload Rubric / Answer Key (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "rubric_placeholder": "Paste grading criteria, point weights, and expected key concepts...",
        "grade_sub_header": "02 / STUDENT SUBMISSION TO GRADE",
        "grade_sub_uploader": "Upload Student Assignment (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "grade_sub_placeholder": "Paste the student's essay, code explanation, or answer here...",
        "btn_grade": "Run Rubric Evaluation →",
        "grade_out_header": "### [ AUTOMATED GRADING REPORT ]",
        "btn_download_report": "Export Report (.txt)",
        "btn_teacher_run": "Execute Curriculum Analysis →",
        "teacher_out_header": "### [ EDUCATOR ADVISORY OUTPUT ]",
        "ai_key_label": "OPENAI API KEY (OPTIONAL)",
        "gemini_key_label": "GEMINI API KEY (HANDWRITTEN OCR)",
        "badge_authenticated": "● SESSION AUTHENTICATED // EDUCATOR CLEARANCE",
        "btn_logout": "Lock Session",
        "feat1_num": "01",
        "feat1_title": "Material Grounded",
        "feat1_sub": "Zero external hallucination",
        "feat2_num": "02",
        "feat2_title": "Socratic Friction",
        "feat2_sub": "Cold diagnostic hints only",
        "feat3_num": "03",
        "feat3_title": "Multimodal Shield",
        "feat3_sub": "OCR + 20s Audio + Cosine",
        "feat4_num": "04",
        "feat4_title": "Rubric Studio",
        "feat4_sub": "Automated educator grading",
        "status_engine_live": "LIVE // GPT-4O-MINI",
        "status_engine_mock": "SANDBOX // LOCAL ENGINE"
    },
    "Indonesian": {
        "eyebrow": "KOLEKSI '26 // @VERA-TRI.SYSTEM",
        "title_prefix": "VERA-TRI",
        "title_italic": "Socratic Box",
        "title_role_pre": "Sebuah",
        "title_role_bold": "Mesin Integritas AI",
        "title_role_post": "yang dirancang untuk ketegasan akademik.",
        "subtitle": "Evaluasi Sokratik berbasis materi yang objektif, verifikasi koherensi OCR & suara multimodal, serta studio penilaian rubrik otomatis.",
        "role_label": "MODE OPERASIONAL",
        "role_student": "Sandbox Siswa",
        "role_teacher": "Portal Guru",
        "theme_label": "TAMPILAN PERMUKAAN",
        "lang_label": "BAHASA ANTARMUKA",
        "tab_sandbox": "01 // Socratic Sandbox",
        "tab_verify": "02 // Verifikasi Esai-Suara",
        "mat_header": "01 / MATERI PEMBELAJARAN (BATAS KONTEKS WAJIB)",
        "mat_caption": "Unggah atau tempel materi. Evaluasi dibatasi secara ketat pada ruang lingkup ini.",
        "mat_uploader": "Unggah Berkas Referensi (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "mat_placeholder": "Wajib: Unggah berkas atau tempel materi untuk mengunci batas pengetahuan AI...",
        "sub_header": "02 / JAWABAN SISWA",
        "sub_caption": "Kirimkan pertanyaan atau jawaban Anda untuk evaluasi diagnostik yang tegas.",
        "sub_uploader": "Unggah Berkas Jawaban (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "sub_placeholder": "Tuliskan jawaban, esai, atau pertanyaan Anda di sini...",
        "btn_evaluate": "Jalankan Evaluasi Sokratik →",
        "btn_demo": "✦ Muat Contoh Materi",
        "verdict_title": "### [ VONIS SISTEM ]",
        "err_no_mat": "Kesalahan: Materi pembelajaran wajib diisi untuk menentukan batas konteks.",
        "err_no_sub": "Mohon masukkan jawaban atau pertanyaan Anda sebelum melakukan evaluasi.",
        "verify_header": "Protokol Otentisitas Esai & Suara Multimodal",
        "verify_desc": "Unggah dokumen atau foto tugas Anda, lalu buktikan pemahaman melalui ringkasan tertulis atau penjelasan lisan menggunakan TF-IDF Cosine Similarity.",
        "orig_step": "01 / TUGAS ASLI (DOKUMEN ATAU FOTO)",
        "orig_uploader": "Unggah Tugas (.txt, .md, .pdf, .docx, .xlsx, .csv, .png, .jpg, .jpeg)",
        "photo_mode_label": "MODE EKSTRAKSI FOTO",
        "photo_mode_printed": "Cetakan / Ketikan (Tesseract OCR)",
        "photo_mode_handwritten": "Tulisan Tangan (Gemini Vision AI)",
        "orig_placeholder": "Teks tugas lengkap hasil ekstraksi atau tempelan (tinjau atau edit sebelum validasi)...",
        "sum_step": "02 / RINGKASAN TERTULIS ATAU PENJELASAN LISAN",
        "input_mode_label": "METODE INPUT RINGKASAN",
        "input_mode_manual": "Input Teks Manual",
        "input_mode_voice": "Rekaman Suara (Mulai/Berhenti)",
        "spoken_lang_label": "BAHASA LISAN",
        "quiet_room_notice": "🔇 **Pengingat Ruangan Tenang:** Rekam ringkasan lisan Anda di ruangan yang tenang dan bebas bising serta berbicara dengan jelas agar transkripsi akurat.",
        "transcribed_label": "Hasil Transkripsi / Ringkasan (Tinjau sebelum validasi):",
        "sum_placeholder": "Tuliskan ringkasan singkat pekerjaan Anda atau rekam penjelasan suara di atas...",
        "btn_verify": "Validasi Skor Koherensi →",
        "btn_reset": "↺ Reset Percobaan",
        "ver_pass": "✅ TERAUTENTIKASI: Ambang batas koherensi terpenuhi (Skor ≥ 0,40). Tugas terverifikasi.",
        "ver_fail": "❌ DITOLAK: Keselarasan semantik rendah (Skor < 0,40). Sisa percobaan: ",
        "ver_warn": "⚠️ PERINGATAN RESMI: Batas maksimal 3 percobaan terlampaui. Terdeteksi potensi plagiarisme AI — Tugas DIBATALKAN (Skor: 0).",
        "teacher_title_1": "Studio",
        "teacher_title_2": "Penilaian Guru",
        "teacher_sub": "Ruang kerja monokrom terproteksi untuk penilaian rubrik otomatis, audit kerentanan AI, dan perencanaan ajar.",
        "pwd_title": "🔒 OTENTIKASI PENDIDIK DIPERLUKAN",
        "pwd_label": "Masukkan Kata Sandi Akses Guru:",
        "btn_login": "Buka Portal →",
        "err_pwd": "Akses ditolak. Petunjuk: veratri2026",
        "teacher_option_label": "PILIH MODUL OPERASIONAL",
        "teacher_opt1": "Asisten Penilaian AI (Evaluasi Berbasis Rubrik)",
        "teacher_opt2": "Audit Tugas (Analisis Kerentanan AI)",
        "teacher_opt3": "Arsitektur Perencanaan Pembelajaran",
        "teacher_opt4": "Generator Tugas Kreatif (HOTS)",
        "teacher_opt5": "AI Writing Pattern Checker (Deteksi Pola Tulisan AI)",
        "ai_check_header": "Analisis Pola Tulisan AI pada Tugas Siswa",
        "ai_check_uploader": "Unggah esai/tugas siswa (.txt, .md, .pdf, .docx, .xlsx, .csv):",
        "ai_check_placeholder": "Tempel teks siswa di sini untuk memeriksa variasi kalimat (burstiness), frasa generik khas AI, dan kedalaman argumen...",
        "btn_ai_check": "Jalankan Cek Pola AI →",
        "ai_check_out_header": "### Laporan Analisis Pola Tulisan AI",
        "rubric_header": "01 / RUBRIK PENILAIAN & KUNCI JAWABAN (WAJIB)",
        "rubric_uploader": "Unggah Rubrik / Kunci Jawaban (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "rubric_placeholder": "Tempel kriteria penilaian, bobot poin, dan konsep kunci yang diharapkan...",
        "grade_sub_header": "02 / JAWABAN SISWA YANG AKAN DINILAI",
        "grade_sub_uploader": "Unggah Berkas Tugas Siswa (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "grade_sub_placeholder": "Tempel esai atau jawaban siswa di sini...",
        "btn_grade": "Jalankan Evaluasi Rubrik →",
        "grade_out_header": "### [ LAPORAN PENILAIAN OTOMATIS ]",
        "btn_download_report": "Unduh Laporan (.txt)",
        "btn_teacher_run": "Jalankan Analisis Kurikulum →",
        "teacher_out_header": "### [ REKOMENDASI PENDIDIK ]",
        "ai_key_label": "KUNCI API OPENAI (OPSIONAL)",
        "gemini_key_label": "KUNCI API GEMINI (OCR TULISAN TANGAN)",
        "badge_authenticated": "● SESI TERAUTENTIKASI // AKSES PENDIDIK",
        "btn_logout": "Kunci Sesi",
        "feat1_num": "01",
        "feat1_title": "Berbasis Materi",
        "feat1_sub": "Nol asumsi eksternal",
        "feat2_num": "02",
        "feat2_title": "Friksi Sokratik",
        "feat2_sub": "Petunjuk diagnostik singkat",
        "feat3_num": "03",
        "feat3_title": "Perisai Multimodal",
        "feat3_sub": "OCR + Audio 20d + Kosinus",
        "feat4_num": "04",
        "feat4_title": "Studio Rubrik",
        "feat4_sub": "Penilaian otomatis terukur",
        "status_engine_live": "AKTIF // GPT-4O-MINI",
        "status_engine_mock": "SANDBOX // MESIN LOKAL"
    },
    "Javanese": {
        "eyebrow": "KOLEKSI '26 // @VERA-TRI.SYSTEM",
        "title_prefix": "VERA-TRI",
        "title_italic": "Socratic Box",
        "title_role_pre": "Sawijining",
        "title_role_bold": "Mesin Integritas AI",
        "title_role_post": "ingkang dipunrancang kagem katentreman akademik.",
        "subtitle": "Evaluasi Sokratik adhedhasar materi ingkang objektif, verifikasi koherensi OCR & swara multimodal, saha studio biji rubrik otomatis.",
        "role_label": "MODE OPERASIONAL",
        "role_student": "Sandbox Siswa",
        "role_teacher": "Portal Guru",
        "theme_label": "TAMPILAN PERMUKAAN",
        "lang_label": "BASA ANTARMUKA",
        "tab_sandbox": "01 // Socratic Sandbox",
        "tab_verify": "02 // Verifikasi Esai-Swara",
        "mat_header": "01 / MATERI PIWULANGAN (WATES KONTEKS WAJIB)",
        "mat_caption": "Unggah utawa tempel materi. Evaluasi dibatesi kanthi kenceng ing watesan iki.",
        "mat_uploader": "Unggah Berkas Referensi (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "mat_placeholder": "Wajib: Unggah berkas utawa tempel materi kanggo ngunci wates pangerten AI...",
        "sub_header": "02 / WANGSULAN SISWA",
        "sub_caption": "Kirim pitakon utawa wangsulan sampeyan kanggo evaluasi diagnostik sing tegas.",
        "sub_uploader": "Unggah Berkas Wangsulan (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "sub_placeholder": "Tulis wangsulan, esai, utawa pitakon sampeyan ing kene...",
        "btn_evaluate": "Jalanake Evaluasi Sokratik →",
        "btn_demo": "✦ Muat Tuladha Materi",
        "verdict_title": "### [ VONIS SISTEM ]",
        "err_no_mat": "Luput: Materi piwulangan wajib diisi kanggo nemtokake watesan konteks.",
        "err_no_sub": "Nyuwun tulung lebokake wangsulan utawa pitakon sadurunge evaluasi.",
        "verify_header": "Protokol Otentisitas Esai & Swara Multimodal",
        "verify_desc": "Unggah dokumen utawa foto tugas sampeyan, banjur buktiake pangerten lumantar ringkesan tulisan utawa andharan lisan nganggo TF-IDF Cosine Similarity.",
        "orig_step": "01 / TUGAS ASLI (DOKUMEN UTAWA FOTO)",
        "orig_uploader": "Unggah Tugas (.txt, .md, .pdf, .docx, .xlsx, .csv, .png, .jpg, .jpeg)",
        "photo_mode_label": "MODE EKSTRAKSI FOTO",
        "photo_mode_printed": "Cithakan / Ketikan (Tesseract OCR)",
        "photo_mode_handwritten": "Tulisan Tangan (Gemini Vision AI)",
        "orig_placeholder": "Teks tugas lengkap asil ekstraksi utawa tempelan (priksa utawa edit sadurunge validasi)...",
        "sum_step": "02 / RINGKESAN TERTULIS UTAWA ANDHARAN LISAN",
        "input_mode_label": "METODE INPUT RINGKESAN",
        "input_mode_manual": "Input Teks Manual",
        "input_mode_voice": "Rekaman Swara (Wiwit/Mandheg)",
        "spoken_lang_label": "BASA LISAN",
        "quiet_room_notice": "🔇 **Pènget Papan Sepi:** Rekam ringkesan lisan sampeyan ing ruangan ingkang sepi lan boten rame supados transkripsi akurat.",
        "transcribed_label": "Asil Transkripsi / Ringkesan (Priksa sadurunge validasi):",
        "sum_placeholder": "Tulis ringkesan cekak gaweyan sampeyan utawa rekam andharan swara ing ndhuwur...",
        "btn_verify": "Validasi Skor Koherensi →",
        "btn_reset": "↺ Reset Nyoba",
        "ver_pass": "✅ TERAUTENTIKASI: Watesan koherensi kasil (Skor ≥ 0,40). Tugas terverifikasi.",
        "ver_fail": "❌ DITOLAK: Keselarasan semantik cendhek (Skor < 0,40). Sisa nyoba: ",
        "ver_warn": "⚠️ PERINGATAN RESMI: Wates maksimal 3 nyoba sampun telas. Potensi plagiarisme AI terdeteksi — Tugas DIBATALAKE (Skor: 0).",
        "teacher_title_1": "Studio",
        "teacher_title_2": "Biji Guru",
        "teacher_sub": "Papan wadi monokrom kanggo biji rubrik otomatis, audit karentanan AI, lan rencana piwulangan.",
        "pwd_title": "🔒 OTENTIKASI PENDIDIK DIPUNBUTUHAKE",
        "pwd_label": "Lebokake Sandi Wadi Guru:",
        "btn_login": "Muka Portal →",
        "err_pwd": "Sandi wadi salah. Pituduh: veratri2026",
        "teacher_option_label": "PILIH MODUL OPERASIONAL",
        "teacher_opt1": "Asisten Biji AI (Evaluasi Adhedhasar Rubrik)",
        "teacher_opt2": "Audit Tugas (Analisis Karentanan AI)",
        "teacher_opt3": "Arsitektur Perencanaan Piwulangan",
        "teacher_opt4": "Generator Tugas Kreatif (HOTS)",
        "teacher_opt5": "AI Writing Pattern Checker (Deteksi Pola Tulisan AI)",
        "ai_check_header": "Analisis Pola Tulisan AI ing Tugas Siswa",
        "ai_check_uploader": "Unggah tugas siswa (.txt, .md, .pdf, .docx, .xlsx, .csv):",
        "ai_check_placeholder": "Tempel teks siswa ing kene kanggo mriksa variasi ukara, frasa generik khas AI, lan jerone panalaran...",
        "btn_ai_check": "Jalankan Cek Pola AI →",
        "ai_check_out_header": "### Laporan Analisis Pola Tulisan AI",
        "rubric_header": "01 / RUBRIK BIJI & KUNCI WANGSULAN (WAJIB)",
        "rubric_uploader": "Unggah Rubrik / Kunci Wangsulan (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "rubric_placeholder": "Tempel kriteria biji, bobot poin, lan konsep utama sing dikarepake...",
        "grade_sub_header": "02 / WANGSULAN SISWA SING AREP DIBIJI",
        "grade_sub_uploader": "Unggah Berkas Tugas Siswa (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "grade_sub_placeholder": "Tempel esai utawa wangsulan siswa ing kene...",
        "btn_grade": "Jalanake Evaluasi Rubrik →",
        "grade_out_header": "### [ LAPORAN BIJI OTOMATIS ]",
        "btn_download_report": "Undhuh Laporan (.txt)",
        "btn_teacher_run": "Jalanake Analisis Kurikulum →",
        "teacher_out_header": "### [ REKOMENDASI PENDIDIK ]",
        "ai_key_label": "KUNCI API OPENAI (OPSIONAL)",
        "gemini_key_label": "KUNCI API GEMINI (OCR TULISAN TANGAN)",
        "badge_authenticated": "● SESI TERAUTENTIKASI // AKSES PENDIDIK",
        "btn_logout": "Kunci Sesi",
        "feat1_num": "01",
        "feat1_title": "Adhedhasar Materi",
        "feat1_sub": "Nol asumsi eksternal",
        "feat2_num": "02",
        "feat2_title": "Friksi Sokratik",
        "feat2_sub": "Pituduh diagnostik cekak",
        "feat3_num": "03",
        "feat3_title": "Tameng Multimodal",
        "feat3_sub": "OCR + Audio 20d + Kosinus",
        "feat4_num": "04",
        "feat4_title": "Studio Rubrik",
        "feat4_sub": "Biji otomatis terukur",
        "status_engine_live": "AKTIF // GPT-4O-MINI",
        "status_engine_mock": "SANDBOX // MESIN LOKAL"
    }
}

SAMPLE_PRESETS = {
    "English": {
        "material": "Photosynthesis occurs in chloroplasts using chlorophyll to convert light energy, water (H2O), and carbon dioxide (CO2) into glucose (C6H12O6) and oxygen (O2). The light-dependent reactions take place in the thylakoid membranes, while the Calvin cycle occurs in the stroma.",
        "submission": "Photosynthesis happens in the mitochondria and turns oxygen into carbon dioxide during the Calvin cycle in the thylakoids."
    },
    "Indonesian": {
        "material": "Fotosintesis berlangsung di dalam kloroplas menggunakan klorofil untuk mengubah energi cahaya, air (H2O), dan karbon dioksida (CO2) menjadi glukosa (C6H12O6) dan oksigen (O2). Reaksi terang terjadi di membran tilakoid, sedangkan siklus Calvin berlangsung di stroma.",
        "submission": "Fotosintesis terjadi di mitokondria dan mengubah oksigen menjadi karbon dioksida saat siklus Calvin di membran tilakoid."
    },
    "Javanese": {
        "material": "Fotosintesis kedadeyan ing kloroplas nganggo klorofil kanggo ngowahi energi cahya, banyu (H2O), lan karbon dioksida (CO2) dadi glukosa (C6H12O6) lan oksigen (O2). Reaksi padhang ana ing membran tilakoid, dene siklus Calvin ana ing stroma.",
        "submission": "Fotosintesis kedadeyan ing mitokondria lan ngowahi oksigen dadi karbon dioksida nalika siklus Calvin ing tilakoid."
    }
}


# ---------------------------------------------------------
# Helper Functions: Document, Image OCR & Audio Processing
# ---------------------------------------------------------
def extract_text_from_image(uploaded_file, photo_mode: str, gemini_api_key: str = None) -> str:
    """Extracts text from assignment photos (.png, .jpg, .jpeg) via Gemini Vision or Tesseract OCR."""
    if not HAS_PIL:
        st.warning("⚠️ `Pillow` missing. Install via `pip install Pillow` to process images.")
        return ""

    try:
        uploaded_file.seek(0)
        image = Image.open(uploaded_file)

        if "Handwritten" in photo_mode or "Tulisan Tangan" in photo_mode:
            active_gemini_key = gemini_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not HAS_GEMINI:
                st.warning("⚠️ `google-generativeai` missing. Install via `pip install google-generativeai` for Handwritten OCR.")
                return ""
            if not active_gemini_key:
                st.warning("⚠️ Gemini API Key required for Handwritten Vision OCR. Enter it in the sidebar or set `GEMINI_API_KEY`.")
                return ""

            genai.configure(api_key=active_gemini_key)
            model = genai.GenerativeModel("gemini-2.5-flash")
            prompt = (
                "Transcribe all handwritten text in this student assignment image accurately. "
                "Preserve paragraph structure and return ONLY the extracted plain text without commentary."
            )
            response = model.generate_content([prompt, image])
            return response.text.strip() if response and response.text else ""

        else:
            if not HAS_TESSERACT:
                st.warning("⚠️ `pytesseract` missing. Install via `pip install pytesseract` and system `tesseract-ocr`.")
                return ""
            gray = ImageOps.grayscale(image)
            thresh = gray.point(lambda px: 255 if px > 150 else 0, mode="1")
            extracted_text = pytesseract.image_to_string(thresh, config="--oem 3 --psm 6")
            return extracted_text.strip()

    except Exception as e:
        st.error(f"Error extracting text from image: {e}")
        return ""


def read_uploaded_file(uploaded_file, photo_mode: str = "Printed", gemini_api_key: str = None) -> str:
    """Extracts text content from .txt, .md, .pdf, .docx, .xlsx, .csv, and image files."""
    if uploaded_file is None:
        return ""

    uploaded_file.seek(0)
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

    elif file_name.endswith((".png", ".jpg", ".jpeg")):
        return extract_text_from_image(uploaded_file, photo_mode=photo_mode, gemini_api_key=gemini_api_key)

    else:
        st.error("Unsupported file format.")
        return ""


def convert_audio_to_16k_wav(audio_bytes: bytes) -> bytes:
    """Uses PyAV (`av`) to decode recorded browser audio and resample into 16kHz mono PCM WAV (pcm_s16le)."""
    if not HAS_AV:
        raise RuntimeError("`av` (PyAV) is not installed. Run `pip install av` to enable audio conversion.")

    input_buffer = io.BytesIO(audio_bytes)
    output_buffer = io.BytesIO()

    with av.open(input_buffer) as in_container:
        in_stream = next((s for s in in_container.streams if s.type == "audio"), None)
        if in_stream is None:
            raise ValueError("No audio stream found in recorded data.")

        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)

        with av.open(output_buffer, mode="w", format="wav") as out_container:
            out_stream = out_container.add_stream("pcm_s16le", rate=16000)
            out_stream.layout = "mono"

            for frame in in_container.decode(in_stream):
                resampled_frames = resampler.resample(frame)
                for r_frame in resampled_frames:
                    for packet in out_stream.encode(r_frame):
                        out_container.mux(packet)

            for r_frame in resampler.resample(None):
                for packet in out_stream.encode(r_frame):
                    out_container.mux(packet)
            for packet in out_stream.encode(None):
                out_container.mux(packet)

    return output_buffer.getvalue()


def transcribe_long_audio_chunked(audio_bytes: bytes, spoken_lang: str = "id-ID") -> str:
    """
    Converts audio to 16kHz PCM WAV via PyAV, splits into 20-second chunks,
    and transcribes each segment via `recognize_google` with pause_threshold=2.0.
    """
    if not HAS_SR:
        st.warning("⚠️ `SpeechRecognition` missing. Install via `pip install SpeechRecognition`.")
        return ""
    if not HAS_AV:
        st.warning("⚠️ `av` (PyAV) missing. Install via `pip install av`.")
        return ""

    try:
        wav_bytes = convert_audio_to_16k_wav(audio_bytes)
        recognizer = sr.Recognizer()
        recognizer.pause_threshold = 2.0

        transcript_segments = []
        chunk_duration_sec = 20

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sample_rate = wf.getframerate()
            sample_width = wf.getsampwidth()
            n_channels = wf.getnchannels()
            total_frames = wf.getnframes()
            frames_per_chunk = int(sample_rate * chunk_duration_sec)

            if total_frames == 0:
                return ""

            start_frame = 0
            while start_frame < total_frames:
                wf.setpos(start_frame)
                raw_pcm = wf.readframes(frames_per_chunk)
                start_frame += frames_per_chunk

                if not raw_pcm:
                    continue

                chunk_io = io.BytesIO()
                with wave.open(chunk_io, "wb") as chunk_wf:
                    chunk_wf.setnchannels(n_channels)
                    chunk_wf.setsampwidth(sample_width)
                    chunk_wf.setframerate(sample_rate)
                    chunk_wf.writeframes(raw_pcm)
                chunk_io.seek(0)

                with sr.AudioFile(chunk_io) as source:
                    audio_data = recognizer.record(source)
                    try:
                        segment_text = recognizer.recognize_google(audio_data, language=spoken_lang)
                        if segment_text.strip():
                            transcript_segments.append(segment_text.strip())
                    except sr.UnknownValueError:
                        continue
                    except sr.RequestError as req_err:
                        st.error(f"Speech recognition API error: {req_err}")
                        break

        return " ".join(transcript_segments).strip()

    except Exception as e:
        st.error(f"Audio transcription error: {e}")
        return ""


# ---------------------------------------------------------
# Page Configuration & Session State Initialization
# ---------------------------------------------------------
st.set_page_config(
    page_title="VERA-TRI // Kinetic Spatial Engine",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

defaults = {
    "theme_mode": "● OBSIDIAN DARK",
    "selected_lang": "English",
    "teacher_authenticated": False,
    "auth_attempts": 0,
    "last_grade_report": "",
    "demo_mat": "",
    "demo_sub": "",
    "verify_orig_text": "",
    "last_orig_sig": "",
    "verify_summary_text": "",
    "last_audio_id": None,
    "verify_status": None,
    "verify_score": None
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ---------------------------------------------------------
# Kinetic Monochrome Noir & Editorial Light CSS Engine
# (GPU-accelerated 60fps transitions, zero layout-shift animations)
# ---------------------------------------------------------
is_dark = st.session_state.theme_mode == "● OBSIDIAN DARK"

if is_dark:
    bg_primary = "#0A0A0C"
    bg_elevated = "rgba(18, 18, 22, 0.78)"
    bg_card = "rgba(22, 22, 27, 0.72)"
    bg_card_hover = "rgba(30, 30, 38, 0.92)"
    bg_sidebar = "rgba(12, 12, 15, 0.92)"
    border_subtle = "rgba(255, 255, 255, 0.10)"
    border_strong = "rgba(255, 255, 255, 0.24)"
    text_primary = "#F4F4F6"
    text_secondary = "#9CA3AF"
    text_muted = "#6B7280"
    btn_bg = "#F4F4F6"
    btn_text = "#0A0A0C"
    btn_hover_bg = "#FFFFFF"
    grid_dot = "rgba(255, 255, 255, 0.08)"
    scan_glow = "rgba(255, 255, 255, 0.04)"
    card_shadow = "0 24px 48px -12px rgba(0, 0, 0, 0.75), inset 0 1px 0 rgba(255, 255, 255, 0.12)"
    color_scheme = "dark"
else:
    bg_primary = "#F5F5F7"
    bg_elevated = "rgba(255, 255, 255, 0.86)"
    bg_card = "rgba(255, 255, 255, 0.78)"
    bg_card_hover = "rgba(255, 255, 255, 0.98)"
    bg_sidebar = "rgba(248, 248, 250, 0.94)"
    border_subtle = "rgba(10, 10, 12, 0.10)"
    border_strong = "rgba(10, 10, 12, 0.26)"
    text_primary = "#0A0A0C"
    text_secondary = "#4B5563"
    text_muted = "#6B7280"
    btn_bg = "#0A0A0C"
    btn_text = "#F5F5F7"
    btn_hover_bg = "#1F2937"
    grid_dot = "rgba(10, 10, 12, 0.09)"
    scan_glow = "rgba(10, 10, 12, 0.03)"
    card_shadow = "0 20px 40px -15px rgba(0, 0, 0, 0.08), inset 0 1px 0 rgba(255, 255, 255, 1)"
    color_scheme = "light"

st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    :root {{
        color-scheme: {color_scheme};
        --ease-out-expo: cubic-bezier(0.16, 1, 0.3, 1);
    }}

    @keyframes matrixDrift {{
        0% {{ background-position: 0px 0px; }}
        100% {{ background-position: 32px 32px; }}
    }}

    @keyframes smoothReveal {{
        from {{
            opacity: 0;
            transform: translate3d(0, 14px, 0);
        }}
        to {{
            opacity: 1;
            transform: translate3d(0, 0, 0);
        }}
    }}

    @keyframes pulseDot {{
        0%, 100% {{ opacity: 1; transform: scale(1); }}
        50% {{ opacity: 0.4; transform: scale(0.85); }}
    }}

    /* Base Canvas + Subtle Animated Dot Matrix */
    .stApp, [data-testid="stAppViewContainer"] {{
        background-color: {bg_primary} !important;
        background-image: radial-gradient({grid_dot} 1px, transparent 1px) !important;
        background-size: 32px 32px !important;
        animation: matrixDrift 24s linear infinite;
        color: {text_primary} !important;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }}

    [data-testid="stHeader"] {{
        background: transparent !important;
    }}

    .block-container {{
        max-width: 1180px !important;
        padding-top: 1.8rem !important;
        padding-bottom: 4rem !important;
        animation: smoothReveal 0.65s var(--ease-out-expo) both;
    }}

    /* Sidebar Glass Surface */
    section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {{
        background: {bg_sidebar} !important;
        backdrop-filter: blur(24px) saturate(160%) !important;
        -webkit-backdrop-filter: blur(24px) saturate(160%) !important;
        border-right: 1px solid {border_subtle} !important;
    }}

    /* Universal High-Contrast Typography */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp span, .stApp label, .stApp li,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] strong {{
        color: {text_primary} !important;
    }}
    [data-testid="stCaptionContainer"] p {{
        color: {text_secondary} !important;
    }}

    /* Top Floating Capsule Bar (Portfolio Inspired) */
    .capsule-nav {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: {bg_elevated};
        backdrop-filter: blur(24px) saturate(180%);
        -webkit-backdrop-filter: blur(24px) saturate(180%);
        border: 1px solid {border_subtle};
        border-radius: 999px;
        padding: 10px 22px;
        margin-bottom: 2.2rem;
        box-shadow: {card_shadow};
        transition: border-color 0.3s var(--ease-out-expo), transform 0.3s var(--ease-out-expo);
    }}
    .capsule-nav:hover {{
        border-color: {border_strong};
    }}
    .capsule-brand {{
        display: flex;
        align-items: center;
        gap: 10px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        color: {text_primary} !important;
    }}
    .capsule-orb {{
        width: 24px;
        height: 24px;
        border-radius: 50%;
        background: {btn_bg};
        color: {btn_text} !important;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.75rem;
        font-weight: 700;
    }}
    .capsule-links {{
        display: flex;
        gap: 20px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.06em;
        color: {text_secondary} !important;
    }}
    .capsule-status {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        padding: 4px 12px;
        border-radius: 999px;
        border: 1px solid {border_subtle};
        background: {bg_card};
        color: {text_primary} !important;
    }}
    .status-dot {{
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #10B981;
        animation: pulseDot 2s infinite;
    }}

    /* Editorial Hero Layout + Interactive 3D Specimen Card */
    .hero-grid {{
        display: grid;
        grid-template-columns: 1.55fr 0.85fr;
        gap: 28px;
        align-items: center;
        margin-bottom: 2.2rem;
    }}
    @media (max-width: 900px) {{
        .hero-grid {{ grid-template-columns: 1fr; }}
    }}

    .mono-eyebrow {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: {text_secondary} !important;
        margin-bottom: 0.6rem;
    }}

    .editorial-title {{
        font-size: 3.35rem;
        font-weight: 700;
        line-height: 1.06;
        letter-spacing: -0.03em;
        color: {text_primary} !important;
        margin-bottom: 0.5rem;
    }}
    .editorial-serif-italic {{
        font-family: 'Instrument Serif', Georgia, serif !important;
        font-style: italic;
        font-weight: 400;
        font-size: 3.7rem;
        letter-spacing: -0.01em;
    }}

    .editorial-role-line {{
        font-size: 1.35rem;
        color: {text_secondary} !important;
        margin-bottom: 1rem;
        font-weight: 400;
    }}
    .editorial-role-line strong {{
        font-family: 'Instrument Serif', Georgia, serif !important;
        font-style: italic;
        font-weight: 400;
        font-size: 1.7rem;
        color: {text_primary} !important;
    }}

    .editorial-subcopy {{
        font-size: 0.96rem;
        line-height: 1.65;
        color: {text_secondary} !important;
        max-width: 600px;
    }}

    /* 3D-Tilting Specimen / Telemetry ID Card (Inspired by Portrait Card in Video) */
    .specimen-card {{
        background: {bg_card};
        backdrop-filter: blur(24px);
        border: 1px solid {border_subtle};
        border-radius: 22px;
        padding: 18px 20px;
        box-shadow: {card_shadow};
        transition: transform 0.45s var(--ease-out-expo), border-color 0.35s ease, box-shadow 0.45s var(--ease-out-expo);
        will-change: transform;
    }}
    .specimen-card:hover {{
        transform: translate3d(0, -6px, 0) rotateX(2deg) rotateY(-2deg);
        border-color: {border_strong};
    }}
    .specimen-header {{
        display: flex;
        justify-content: space-between;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        letter-spacing: 0.08em;
        color: {text_muted} !important;
        border-bottom: 1px solid {border_subtle};
        padding-bottom: 10px;
        margin-bottom: 14px;
    }}
    .specimen-visual {{
        height: 112px;
        border-radius: 14px;
        border: 1px solid {border_subtle};
        background: linear-gradient(135deg, {scan_glow} 0%, transparent 100%);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        margin-bottom: 14px;
        position: relative;
        overflow: hidden;
    }}
    .specimen-monogram {{
        font-family: 'Instrument Serif', Georgia, serif;
        font-style: italic;
        font-size: 2.5rem;
        letter-spacing: 0.04em;
        color: {text_primary} !important;
    }}
    .specimen-sub-tag {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.65rem;
        letter-spacing: 0.14em;
        color: {text_secondary} !important;
        margin-top: 2px;
    }}
    .specimen-footer {{
        display: flex;
        justify-content: space-between;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.67rem;
        color: {text_secondary} !important;
    }}

    /* 4-Column Bento Metrics Strip */
    .bento-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 14px;
        margin-bottom: 2rem;
    }}
    .bento-card {{
        background: {bg_card};
        backdrop-filter: blur(20px);
        border: 1px solid {border_subtle};
        border-radius: 18px;
        padding: 16px 18px;
        box-shadow: {card_shadow};
        transition: transform 0.35s var(--ease-out-expo), border-color 0.3s ease, background 0.3s ease;
        will-change: transform;
    }}
    .bento-card:hover {{
        transform: translate3d(0, -4px, 0);
        border-color: {border_strong};
        background: {bg_card_hover};
    }}
    .bento-num {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        letter-spacing: 0.1em;
        color: {text_muted} !important;
        margin-bottom: 6px;
    }}
    .bento-title {{
        font-weight: 700;
        font-size: 0.96rem;
        color: {text_primary} !important;
        margin: 0 0 3px 0;
    }}
    .bento-sub {{
        font-size: 0.80rem;
        color: {text_secondary} !important;
        margin: 0;
    }}

    /* Segmented Capsule Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        background: {bg_card} !important;
        backdrop-filter: blur(20px) !important;
        border: 1px solid {border_subtle} !important;
        border-radius: 999px !important;
        padding: 5px !important;
        gap: 6px !important;
        width: fit-content;
        margin-bottom: 1.2rem;
    }}
    button[data-baseweb="tab"] {{
        border-radius: 999px !important;
        padding: 8px 22px !important;
        background: transparent !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.78rem !important;
        letter-spacing: 0.04em !important;
        color: {text_secondary} !important;
        transition: all 0.3s var(--ease-out-expo) !important;
        border: none !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background: {btn_bg} !important;
        color: {btn_text} !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25) !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] p {{
        color: {btn_text} !important;
    }}
    [data-baseweb="tab-highlight"] {{
        display: none !important;
    }}

    /* Crisp Monochrome Inputs & Textareas */
    div[data-baseweb="textarea"], div[data-baseweb="input"] {{
        background: {bg_card} !important;
        backdrop-filter: blur(20px) !important;
        border: 1px solid {border_subtle} !important;
        border-radius: 16px !important;
        transition: border-color 0.25s var(--ease-out-expo), box-shadow 0.25s var(--ease-out-expo) !important;
    }}
    div[data-baseweb="textarea"]:focus-within, div[data-baseweb="input"]:focus-within {{
        border-color: {border_strong} !important;
        box-shadow: 0 0 0 2px {border_subtle} !important;
    }}
    .stTextArea textarea, .stTextInput input {{
        background: transparent !important;
        color: {text_primary} !important;
        caret-color: {text_primary} !important;
        font-size: 0.94rem !important;
        line-height: 1.6 !important;
    }}
    .stTextArea textarea::placeholder, .stTextInput input::placeholder {{
        color: {text_muted} !important;
        opacity: 1 !important;
    }}

    /* Selectbox & Dropdowns */
    div[data-baseweb="select"] > div {{
        background: {bg_card} !important;
        color: {text_primary} !important;
        border: 1px solid {border_subtle} !important;
        border-radius: 14px !important;
    }}
    div[data-baseweb="select"] span, div[data-baseweb="select"] svg {{
        color: {text_primary} !important;
        fill: {text_primary} !important;
    }}
    ul[data-baseweb="menu"] {{
        background: {bg_elevated} !important;
        backdrop-filter: blur(24px) !important;
        border: 1px solid {border_subtle} !important;
        border-radius: 14px !important;
    }}
    ul[data-baseweb="menu"] li {{
        color: {text_primary} !important;
    }}

    /* File Uploader Dropzone */
    [data-testid="stFileUploaderDropzone"] {{
        background: {bg_card} !important;
        border: 1px dashed {border_strong} !important;
        border-radius: 16px !important;
        transition: transform 0.3s var(--ease-out-expo), border-color 0.3s ease !important;
    }}
    [data-testid="stFileUploaderDropzone"]:hover {{
        transform: translate3d(0, -2px, 0);
        border-color: {text_primary} !important;
    }}
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] div {{
        color: {text_primary} !important;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background: {btn_bg} !important;
        color: {btn_text} !important;
        border-radius: 999px !important;
        border: none !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.76rem !important;
    }}

    /* High-Contrast Pill Action Buttons */
    .stButton > button, .stDownloadButton > button {{
        background: {btn_bg} !important;
        color: {btn_text} !important;
        border: 1px solid {border_strong} !important;
        border-radius: 999px !important;
        padding: 0.65rem 1.75rem !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        letter-spacing: -0.01em !important;
        transition: transform 0.3s var(--ease-out-expo), background 0.25s ease, box-shadow 0.3s ease !important;
        will-change: transform;
    }}
    .stButton > button p, .stDownloadButton > button p {{
        color: {btn_text} !important;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        background: {btn_hover_bg} !important;
        transform: translate3d(0, -2px, 0) scale(1.015);
        box-shadow: 0 12px 26px rgba(0, 0, 0, 0.22) !important;
    }}

    /* Alerts & Telemetry Panels */
    .stAlert {{
        background: {bg_card} !important;
        backdrop-filter: blur(22px) !important;
        border: 1px solid {border_strong} !important;
        border-radius: 16px !important;
    }}
    .stAlert p, .stAlert span, .stAlert li {{
        color: {text_primary} !important;
    }}

    .sidebar-telemetry {{
        background: {bg_card};
        border: 1px solid {border_subtle};
        border-radius: 14px;
        padding: 12px 14px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        line-height: 1.65;
        margin-top: 12px;
        color: {text_secondary} !important;
    }}
    </style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Sidebar Configuration & Language Switcher
# ---------------------------------------------------------
st.sidebar.markdown("### ◈ VERA-TRI // OS")
st.sidebar.caption("KINETIC SOCRATIC & SPEECH ENGINE")

theme_choice = st.sidebar.radio(
    TRANSLATIONS[st.session_state.selected_lang]["theme_label"],
    ["● OBSIDIAN DARK", "○ EDITORIAL LIGHT"],
    index=0 if is_dark else 1
)
if theme_choice != st.session_state.theme_mode:
    st.session_state.theme_mode = theme_choice
    st.rerun()

lang_choice = st.sidebar.selectbox(
    TRANSLATIONS[st.session_state.selected_lang]["lang_label"],
    ["English", "Indonesian", "Javanese"],
    index=["English", "Indonesian", "Javanese"].index(st.session_state.selected_lang)
)
if lang_choice != st.session_state.selected_lang:
    st.session_state.selected_lang = lang_choice
    st.rerun()

t = TRANSLATIONS[st.session_state.selected_lang]

role_choice = st.sidebar.radio(
    t["role_label"],
    [t["role_student"], t["role_teacher"]]
)

api_key_input = st.sidebar.text_input(t["ai_key_label"], type="password")
gemini_key_input = st.sidebar.text_input(t["gemini_key_label"], type="password")

active_openai_key = api_key_input or os.environ.get("OPENAI_API_KEY")
engine_badge = t["status_engine_live"] if (HAS_OPENAI and active_openai_key) else t["status_engine_mock"]

st.sidebar.markdown(f"""
    <div class="sidebar-telemetry">
        <strong style="color:{text_primary};">SYSTEM TELEMETRY</strong><br>
        ENGINE : {engine_badge}<br>
        LOCALE : {st.session_state.selected_lang.upper()}<br>
        OCR    : {'READY' if (HAS_TESSERACT or HAS_GEMINI) else 'TEXT-ONLY'}<br>
        AUDIO  : {'16KHZ PYAV 20S' if (HAS_AV and HAS_SR) else 'MANUAL MODE'}
    </div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Core Engines (Socratic Sandbox, AI Grader & Verification)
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
            f"You are the Socratic Box AI Evaluator under the VERA-TRI framework. Follow 5 strict rules:\n"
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

        self.grading_system_prompt = (
            f"You are a rigorous, objective AI Grading Assistant for educators.\n"
            f"Evaluate the student's submission strictly against the provided grading rubric and answer key.\n"
            f"Provide:\n"
            f"1. Overall Numeric Score (0-100)\n"
            f"2. Criterion-by-Criterion Breakdown\n"
            f"3. Key Strengths & Conceptual Gaps\n"
            f"4. Actionable Feedback for the Student\n"
            f"LANGUAGE REQUIREMENT: {lang_map.get(language, 'Respond in English.')}"
        )

        self.ai_checker_system_prompt = (
            f"You are an objective Academic Integrity & Stylistic Analyst for educators under the VERA-TRI framework.\n"
            f"Analyze the student text for stylistic indicators commonly associated with Generative AI (e.g., overly uniform sentence lengths / low burstiness, generic transitional phrases, polished surface fluency with shallow personal/local specificity, repetitive structure).\n"
            f"IMPORTANT: Frame your output strictly as a *probabilistic indicator* (never absolute proof) to guide oral verification.\n"
            f"Provide:\n"
            f"1. AI-Pattern Risk Level (Low / Moderate / High)\n"
            f"2. Observed Stylistic Indicators (bullet points with brief quotes/examples)\n"
            f"3. Recommended Oral Verification Questions (2-3 targeted questions the teacher can ask the student)\n"
            f"LANGUAGE REQUIREMENT: {lang_map.get(language, 'Respond in English.')}"
        )

    def evaluate_student(self, material: str, submission: str) -> str:
        if not self.client:
            mock_responses = {
                "English": "**VERDICT: Incorrect**\n\n*Hint:* Check where light-dependent reactions and the Calvin cycle actually occur in your uploaded material—you swapped the organelles and products.",
                "Indonesian": "**VONIS: Salah**\n\n*Petunjuk:* Periksa kembali di mana reaksi terang dan siklus Calvin berlangsung pada materi Anda—Anda menukar organel dan hasilnya.",
                "Javanese": "**VONIS: Salah**\n\n*Pituduh:* Priksa maneh ing ngendi reaksi padhang lan siklus Calvin kedadeyan ing materi—sampeyan ijol-ijolan organel lan asile."
            }
            return mock_responses.get(self.language, mock_responses["English"])

        try:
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
        except Exception as e:
            return f"⚠️ API Error: {e}"

    def grade_submission(self, rubric: str, submission: str) -> str:
        if not self.client:
            mock_grades = {
                "English": (
                    "**OVERALL SCORE: 78 / 100**\n\n"
                    "**Criterion Breakdown:**\n"
                    "- Core Concept Accuracy: 40/50 (Main definition correct, secondary mechanism incomplete)\n"
                    "- Evidence & Grounding: 23/30 (References key material but lacks specific examples)\n"
                    "- Clarity & Structure: 15/20 (Logical flow, concise phrasing)\n\n"
                    "**Feedback:** Solid foundational grasp of the primary concept, but expand on how the variables interact under edge cases."
                ),
                "Indonesian": (
                    "**SKOR KESELURUHAN: 78 / 100**\n\n"
                    "**Rincian Kriteria:**\n"
                    "- Ketepatan Konsep Utama: 40/50 (Definisi utama benar, mekanisme lanjutan belum lengkap)\n"
                    "- Bukti & Landasan Materi: 23/30 (Merujuk materi inti namun kurang contoh spesifik)\n"
                    "- Kejelasan & Struktur: 15/20 (Alur logis dan ringkas)\n\n"
                    "**Umpan Balik:** Pemahaman dasar sudah baik, namun perlu penjelasan lebih mendalam terkait hubungan antarvariabel."
                ),
                "Javanese": (
                    "**BIJI TOTAL: 78 / 100**\n\n"
                    "**Rincian Kriteria:**\n"
                    "- Ketepatan Konsep Utama: 40/50 (Definisi utama bener, nanging mekanisme terusan durung jangkep)\n"
                    "- Landhesan Materi: 23/30 (Ngarah ing materi inti nanging kurang tuladha)\n"
                    "- Struktur Basa: 15/20 (Runut lan cetha)\n\n"
                    "**Evaluasi:** Pangerten dhasar wis apik, nanging perlu njlentrehake maneh gegayutan antarvariabel."
                )
            }
            return mock_grades.get(self.language, mock_grades["English"])

        try:
            user_prompt = f"--- GRADING RUBRIC / ANSWER KEY ---\n{rubric}\n\n--- STUDENT SUBMISSION ---\n{submission}"
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": self.grading_system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"⚠️ API Error: {e}"

    def assist_teacher(self, mode_key: str, content: str) -> str:
        if not self.client:
            return "**[Advisory Analysis Completed]**\n\nThe prompt requires local context integration and multi-step observational reasoning to prevent direct AI copy-pasting."

        try:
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
        except Exception as e:
            return f"⚠️ API Error: {e}"

    def analyze_ai_patterns(self, text: str) -> str:
        import re
        import statistics

        # Always compute quick local stylistic metrics (sentence burstiness & lexical diversity)
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip().split()) >= 3]
        lengths = [len(s.split()) for s in sentences]
        words = [w.lower() for w in re.findall(r'\b\w+\b', text)]
        unique_ratio = (len(set(words)) / len(words)) if words else 0.0
        avg_len = statistics.mean(lengths) if lengths else 0.0
        std_len = statistics.stdev(lengths) if len(lengths) >= 2 else 0.0

        ai_markers = [
            "in conclusion", "furthermore", "moreover", "it is important to note",
            "delve into", "testament to", "comprehensive", "tapestry", "landscape",
            "kesimpulannya", "selain itu", "penting untuk dicatat", "secara keseluruhan",
            "di sisi lain", "pada era digital ini", "dalam konteks ini"
        ]
        lower_text = text.lower()
        found_markers = [m for m in ai_markers if m in lower_text]

        metrics_summary = (
            f"**Local Stylistic Metrics:** "
            f"{len(words)} words | {len(sentences)} sentences | "
            f"Avg length: {avg_len:.1f} words | Burstiness (Std Dev): {std_len:.1f} | "
            f"Lexical Diversity: {unique_ratio:.2f}"
        )

        if not self.client:
            # Heuristic demo/offline verdict
            score = 0
            if len(sentences) >= 3 and std_len < 4.5:
                score += 1
            if len(found_markers) >= 2:
                score += 1
            if 0.0 < unique_ratio < 0.55 and len(words) >= 60:
                score += 1

            risk = "Low" if score == 0 else ("Moderate" if score == 1 else "High")
            marker_str = ", ".join(f'"{m}"' for m in found_markers) if found_markers else "None detected"
            return (
                f"**AI-Pattern Risk Level: {risk}** *(Local Heuristic Mode — add OpenAI API key for deep LLM analysis)*\n\n"
                f"{metrics_summary}\n\n"
                f"**Common AI Transition Phrases Detected:** {marker_str}\n\n"
                f"*Note: Stylistic checks are only indicative. Always confirm intellectual ownership using Tab 02 (Essay-Speech Verification) or targeted oral questions.*"
            )

        try:
            user_prompt = (
                f"{metrics_summary}\n"
                f"Detected cliché/transition markers: {', '.join(found_markers) if found_markers else 'None'}\n\n"
                f"--- STUDENT TEXT ---\n{text}"
            )
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": self.ai_checker_system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2
            )
            return f"{metrics_summary}\n\n" + response.choices[0].message.content
        except Exception as e:
            return f"⚠️ API Error: {e}"


class AuthenticityVerifier:
    def __init__(self, threshold: float = 0.40):
        self.threshold = threshold

    @staticmethod
    def compute_similarity(text_a: str, text_b: str, language: str = "English") -> float:
        if not text_a.strip() or not text_b.strip():
            return 0.0
        stop_setting = "english" if language == "English" else None
        vectorizer = TfidfVectorizer(stop_words=stop_setting)
        try:
            tfidf = vectorizer.fit_transform([text_a, text_b])
            return float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
        except ValueError:
            return 0.0


engine = SocraticSandboxEngine(api_key=api_key_input, language=st.session_state.selected_lang)
verifier = AuthenticityVerifier(threshold=0.40)


# ---------------------------------------------------------
# Reusable Kinetic Header & Bento Strip Components
# ---------------------------------------------------------
def render_top_capsule(mode_label: str, status_text: str):
    st.markdown(f"""
        <div class="capsule-nav">
            <div class="capsule-brand">
                <span class="capsule-orb">◈</span>
                <span>VERA-TRI</span>
            </div>
            <div class="capsule-links">
                <span>SANDBOX</span>
                <span>•</span>
                <span>OCR + SPEECH</span>
                <span>•</span>
                <span>COSINE ≥ 0.40</span>
                <span>•</span>
                <span>{mode_label.upper()}</span>
            </div>
            <div class="capsule-status">
                <span class="status-dot"></span>
                <span>{status_text}</span>
            </div>
        </div>
    """, unsafe_allow_html=True)


def render_bento_strip(t_dict):
    st.markdown(f"""
        <div class="bento-grid">
            <div class="bento-card">
                <div class="bento-num">{t_dict["feat1_num"]} // BOUNDARY</div>
                <p class="bento-title">{t_dict["feat1_title"]}</p>
                <p class="bento-sub">{t_dict["feat1_sub"]}</p>
            </div>
            <div class="bento-card">
                <div class="bento-num">{t_dict["feat2_num"]} // PEDAGOGY</div>
                <p class="bento-title">{t_dict["feat2_title"]}</p>
                <p class="bento-sub">{t_dict["feat2_sub"]}</p>
            </div>
            <div class="bento-card">
                <div class="bento-num">{t_dict["feat3_num"]} // AUTHENTICITY</div>
                <p class="bento-title">{t_dict["feat3_title"]}</p>
                <p class="bento-sub">{t_dict["feat3_sub"]}</p>
            </div>
            <div class="bento-card">
                <div class="bento-num">{t_dict["feat4_num"]} // ASSESSMENT</div>
                <p class="bento-title">{t_dict["feat4_title"]}</p>
                <p class="bento-sub">{t_dict["feat4_sub"]}</p>
            </div>
        </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# STUDENT MODE INTERFACE
# ---------------------------------------------------------
if role_choice == t["role_student"]:
    render_top_capsule(t["role_student"], engine_badge)

    attempts_used = st.session_state.auth_attempts
    st.markdown(f"""
        <div class="hero-grid">
            <div>
                <div class="mono-eyebrow">{t["eyebrow"]}</div>
                <div class="editorial-title">{t["title_prefix"]} <span class="editorial-serif-italic">{t["title_italic"]}</span></div>
                <div class="editorial-role-line">{t["title_role_pre"]} <strong>{t["title_role_bold"]}</strong> {t["title_role_post"]}</div>
                <div class="editorial-subcopy">{t["subtitle"]}</div>
            </div>
            <div class="specimen-card">
                <div class="specimen-header">
                    <span>@VERA-TRI.CORE</span>
                    <span>01 // SPECIMEN</span>
                </div>
                <div class="specimen-visual">
                    <div class="specimen-monogram">Veritas</div>
                    <div class="specimen-sub-tag">TF-IDF • PYAV • OCR</div>
                </div>
                <div class="specimen-footer">
                    <span>ATTEMPTS: {attempts_used}/3</span>
                    <span>THRESHOLD: 0.40</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    render_bento_strip(t)

    tab1, tab2 = st.tabs([t["tab_sandbox"], t["tab_verify"]])

    # ---------------------------------------------------------
    # TAB 1: SOCRATIC SANDBOX
    # ---------------------------------------------------------
    with tab1:
        if st.button(t["btn_demo"], key="load_demo_btn"):
            preset = SAMPLE_PRESETS[st.session_state.selected_lang]
            st.session_state.demo_mat = preset["material"]
            st.session_state.demo_sub = preset["submission"]

        st.markdown(f"#### {t['mat_header']}")
        st.caption(t["mat_caption"])

        mat_file = st.file_uploader(t["mat_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="stu_mat")
        mat_text = read_uploaded_file(mat_file) if mat_file else st.session_state.demo_mat

        learning_material = st.text_area(
            "Reference Material Scope:",
            value=mat_text,
            height=145,
            placeholder=t["mat_placeholder"]
        )

        st.markdown(f"#### {t['sub_header']}")
        st.caption(t["sub_caption"])

        sub_file = st.file_uploader(t["sub_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="stu_sub")
        sub_text = read_uploaded_file(sub_file) if sub_file else st.session_state.demo_sub

        student_submission = st.text_area(
            "Student Submission:",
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

    # ---------------------------------------------------------
    # TAB 2: MULTIMODAL ESSAY-SPEECH AUTHENTICITY VERIFICATION
    # ---------------------------------------------------------
    with tab2:
        st.subheader(t["verify_header"])
        st.write(t["verify_desc"])

        st.markdown(f"#### {t['orig_step']}")
        orig_file = st.file_uploader(
            t["orig_uploader"],
            type=["txt", "md", "pdf", "docx", "xlsx", "csv", "png", "jpg", "jpeg"],
            key="ver_orig"
        )

        photo_mode = t["photo_mode_printed"]
        if orig_file is not None and orig_file.name.lower().endswith((".png", ".jpg", ".jpeg")):
            photo_mode = st.radio(
                t["photo_mode_label"],
                [t["photo_mode_printed"], t["photo_mode_handwritten"]],
                horizontal=True,
                key="photo_ocr_mode"
            )

        if orig_file is not None:
            current_sig = f"{orig_file.name}_{orig_file.size}_{photo_mode}"
            if current_sig != st.session_state.last_orig_sig:
                with st.spinner("Extracting text from uploaded assignment..."):
                    extracted = read_uploaded_file(
                        orig_file,
                        photo_mode=photo_mode,
                        gemini_api_key=gemini_key_input
                    )
                    st.session_state.verify_orig_text = extracted
                    st.session_state.last_orig_sig = current_sig

        original_doc = st.text_area(
            "Reference Assignment Text (Review or Edit):",
            key="verify_orig_text",
            height=145,
            placeholder=t["orig_placeholder"]
        )

        st.markdown(f"#### {t['sum_step']}")
        input_method = st.radio(
            t["input_mode_label"],
            [t["input_mode_manual"], t["input_mode_voice"]],
            horizontal=True,
            key="summary_input_method"
        )

        spoken_lang = "id-ID"
        if input_method == t["input_mode_voice"]:
            st.info(t["quiet_room_notice"])
            spoken_lang = st.selectbox(
                t["spoken_lang_label"],
                ["id-ID", "en-US"],
                index=0 if st.session_state.selected_lang != "English" else 1,
                key="spoken_lang_select"
            )

            if not HAS_MIC_RECORDER:
                st.warning("⚠️ `streamlit-mic-recorder` is not installed. Install via `pip install streamlit-mic-recorder` or switch to Manual Text Input.")
            else:
                audio_recording = mic_recorder(
                    start_prompt="🎙️ Start Recording",
                    stop_prompt="⏹️ Stop Recording",
                    just_once=False,
                    use_container_width=False,
                    key="speech_mic_recorder"
                )

                if audio_recording and audio_recording.get("bytes"):
                    st.audio(audio_recording["bytes"])
                    rec_id = audio_recording.get("id") or hash(audio_recording["bytes"])
                    if rec_id != st.session_state.last_audio_id:
                        with st.spinner("Resampling to 16kHz PCM WAV & transcribing 20s segments..."):
                            transcribed = transcribe_long_audio_chunked(
                                audio_recording["bytes"],
                                spoken_lang=spoken_lang
                            )
                            st.session_state.verify_summary_text = transcribed
                            st.session_state.last_audio_id = rec_id

        summary_doc = st.text_area(
            t["transcribed_label"],
            key="verify_summary_text",
            height=120,
            placeholder=t["sum_placeholder"]
        )

        col_v1, col_v2 = st.columns([2, 1])
        with col_v1:
            validate_clicked = st.button(
                t["btn_verify"],
                type="primary",
                disabled=(st.session_state.auth_attempts >= 3 or st.session_state.verify_status == "passed")
            )
        with col_v2:
            if st.button(t["btn_reset"], key="reset_verify_btn"):
                st.session_state.auth_attempts = 0
                st.session_state.verify_status = None
                st.session_state.verify_score = None
                st.session_state.verify_summary_text = ""
                st.session_state.last_audio_id = None
                st.rerun()

        if validate_clicked:
            if not original_doc.strip() or not summary_doc.strip():
                st.error("Both the reference assignment text and the summary/speech transcription are required.")
            else:
                eval_lang = "English" if (input_method == t["input_mode_voice"] and spoken_lang == "en-US") else st.session_state.selected_lang
                score = verifier.compute_similarity(original_doc, summary_doc, language=eval_lang)
                st.session_state.verify_score = score

                if score >= 0.40:
                    st.session_state.verify_status = "passed"
                else:
                    st.session_state.auth_attempts += 1
                    st.session_state.verify_status = "voided" if st.session_state.auth_attempts >= 3 else "failed"

        if st.session_state.verify_score is not None:
            st.markdown(f"#### Cosine Similarity Score: `{st.session_state.verify_score:.4f}` (Threshold: `≥ 0.40`)")
            if st.session_state.verify_status == "passed":
                st.success(t["ver_pass"])
            elif st.session_state.verify_status == "failed":
                remaining = max(0, 3 - st.session_state.auth_attempts)
                st.error(f"{t['ver_fail']}{remaining}")
            elif st.session_state.verify_status == "voided":
                st.error(t["ver_warn"])


# ---------------------------------------------------------
# TEACHER MODE INTERFACE (PASSWORD-PROTECTED)
# ---------------------------------------------------------
else:
    render_top_capsule(t["role_teacher"], engine_badge)

    st.markdown(f"""
        <div class="hero-grid">
            <div>
                <div class="mono-eyebrow">EDUCATOR CLEARANCE // @VERA-TRI.STUDIO</div>
                <div class="editorial-title">{t["teacher_title_1"]} <span class="editorial-serif-italic">{t["teacher_title_2"]}</span></div>
                <div class="editorial-subcopy">{t["teacher_sub"]}</div>
            </div>
            <div class="specimen-card">
                <div class="specimen-header">
                    <span>PORTAL.SECURITY</span>
                    <span>02 // RUBRIC</span>
                </div>
                <div class="specimen-visual">
                    <div class="specimen-monogram">Studio</div>
                    <div class="specimen-sub-tag">RUBRIC • AUDIT • HOTS</div>
                </div>
                <div class="specimen-footer">
                    <span>STATUS: {'UNLOCKED' if st.session_state.teacher_authenticated else 'LOCKED'}</span>
                    <span>MODE: EDUCATOR</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    render_bento_strip(t)

    if not st.session_state.teacher_authenticated:
        st.markdown(f"#### {t['pwd_title']}")
        pwd = st.text_input(t["pwd_label"], type="password")
        if st.button(t["btn_login"]):
            if pwd == "veratri2026":
                st.session_state.teacher_authenticated = True
                st.rerun()
            else:
                st.error(t["err_pwd"])
    else:
        col_auth1, col_auth2 = st.columns([3, 1])
        with col_auth1:
            st.success(t["badge_authenticated"])
        with col_auth2:
            if st.button(t["btn_logout"]):
                st.session_state.teacher_authenticated = False
                st.rerun()

        st.divider()

        teacher_option = st.selectbox(
            t["teacher_option_label"],
            [t["teacher_opt1"], t["teacher_opt2"], t["teacher_opt3"], t["teacher_opt4"], t["teacher_opt5"]]
        )

        # -----------------------------------------------------
        # OPTION 1: AI GRADING ASSISTANT
        # -----------------------------------------------------
        if teacher_option == t["teacher_opt1"]:
            st.markdown(f"#### {t['rubric_header']}")
            rub_file = st.file_uploader(t["rubric_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="rub_file")
            rub_text = read_uploaded_file(rub_file) if rub_file else ""
            rubric_input = st.text_area(
                "Rubric / Answer Key:",
                value=rub_text,
                height=130,
                placeholder=t["rubric_placeholder"]
            )

            st.markdown(f"#### {t['grade_sub_header']}")
            gsub_file = st.file_uploader(t["grade_sub_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="gsub_file")
            gsub_text = read_uploaded_file(gsub_file) if gsub_file else ""
            grade_sub_input = st.text_area(
                "Student Submission:",
                value=gsub_text,
                height=145,
                placeholder=t["grade_sub_placeholder"]
            )

            if st.button(t["btn_grade"], type="primary"):
                if not rubric_input.strip() or not grade_sub_input.strip():
                    st.warning("Both the grading rubric and the student submission are required.")
                else:
                    with st.spinner("Evaluating student work against rubric..."):
                        grade_res = engine.grade_submission(rubric_input, grade_sub_input)
                        st.session_state.last_grade_report = grade_res

            if st.session_state.last_grade_report:
                st.markdown(t["grade_out_header"])
                st.info(st.session_state.last_grade_report)
                st.download_button(
                    label=t["btn_download_report"],
                    data=st.session_state.last_grade_report,
                    file_name="VERA_TRI_Grading_Report.txt",
                    mime="text/plain"
                )

        # -----------------------------------------------------
        # OPTION 5: AI WRITING PATTERN CHECKER
        # -----------------------------------------------------
        elif teacher_option == t["teacher_opt5"]:
            st.markdown(f"#### {t['ai_check_header']}")
            ai_file = st.file_uploader(
                t["ai_check_uploader"],
                type=["txt", "md", "pdf", "docx", "xlsx", "csv"],
                key="ai_check_file"
            )
            ai_file_text = read_uploaded_file(ai_file) if ai_file else ""
            ai_check_input = st.text_area(
                "Student Text to Analyze:",
                value=ai_file_text,
                height=160,
                placeholder=t["ai_check_placeholder"]
            )

            if st.button(t["btn_ai_check"], type="primary"):
                if not ai_check_input.strip():
                    st.warning("Please paste student text or upload a file first.")
                else:
                    with st.spinner("Analyzing stylistic patterns & burstiness..."):
                        ai_report = engine.analyze_ai_patterns(ai_check_input)
                        st.session_state.last_ai_pattern_report = ai_report

            if st.session_state.get("last_ai_pattern_report"):
                st.markdown(t["ai_check_out_header"])
                st.info(st.session_state.last_ai_pattern_report)
                st.download_button(
                    label=t["btn_download_report"],
                    data=st.session_state.last_ai_pattern_report,
                    file_name="VERA_TRI_AI_Pattern_Report.txt",
                    mime="text/plain"
                )

        # -----------------------------------------------------
        # OPTIONS 2, 3, 4: CURRICULUM SHIELDING & PLANNING
        # -----------------------------------------------------
        else:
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
