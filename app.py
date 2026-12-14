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
        "pill_badge": "✦ Liquid Glass Spatial Engine • VERA-TRI",
        "title_line1": "Think Deeper in",
        "title_line2": "Every Moment",
        "subtitle": "Material-grounded, cynicism-driven 3D Socratic Box engineered for curriculum integrity, multimodal authenticity verification, and automated rubric grading.",
        "role_label": "Operational Role",
        "role_student": "Student Mode (Socratic Sandbox)",
        "role_teacher": "Teacher Mode (Protected Portal)",
        "theme_label": "Visual Theme",
        "lang_label": "Interface Language",
        "tab_sandbox": "📝 Socratic Sandbox",
        "tab_verify": "🎙️ Essay-Speech Verification",
        "mat_header": "1. Grounding Material (Mandatory Scope)",
        "mat_caption": "Upload or paste learning resources. Evaluation is strictly confined to this scope.",
        "mat_uploader": "Upload Reference Material (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "mat_placeholder": "Mandatory: Upload a file above or paste study material here to lock the AI's knowledge boundary...",
        "sub_header": "2. Student Submission",
        "sub_caption": "Submit your question or proposed answer for cold, diagnostic feedback.",
        "sub_uploader": "Upload Submission File (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "sub_placeholder": "Type your answer, essay response, or question here...",
        "btn_evaluate": "Submit for Socratic Verdict →",
        "btn_demo": "✨ Load Sample Material & Answer",
        "verdict_title": "### 📦 Socratic Box Verdict",
        "err_no_mat": "Error: Learning material is mandatory to establish contextual boundaries.",
        "err_no_sub": "Please enter your submission before evaluating.",
        "verify_header": "Multimodal Essay-Speech Authenticity Engine",
        "verify_desc": "Upload your written or photographed assignment, then verify conceptual ownership via a written summary or voice explanation using TF-IDF Cosine Similarity.",
        "orig_step": "Step 1: Original Assignment (Document or Photo)",
        "orig_uploader": "Upload Assignment (.txt, .md, .pdf, .docx, .xlsx, .csv, .png, .jpg, .jpeg)",
        "photo_mode_label": "Photo Extraction Mode",
        "photo_mode_printed": "Printed / Typed (Tesseract OCR)",
        "photo_mode_handwritten": "Handwritten (Gemini Vision AI)",
        "orig_placeholder": "Extracted or pasted complete assignment text (you may review/edit before verifying)...",
        "sum_step": "Step 2: Summary or Oral Explanation",
        "input_mode_label": "Summary Input Method",
        "input_mode_manual": "Manual Text Input",
        "input_mode_voice": "Voice Recording (Start/Stop Button)",
        "spoken_lang_label": "Spoken Language",
        "quiet_room_notice": "🔇 **Quiet Environment Reminder:** Please record your oral summary in a quiet, noise-free room and speak clearly near your microphone for accurate transcription.",
        "transcribed_label": "Transcribed / Entered Summary (Review before validating):",
        "sum_placeholder": "Type a concise summary of your work or record your voice explanation above...",
        "btn_verify": "Validate Coherence Score →",
        "btn_reset": "🔄 Reset Attempts & Audio",
        "ver_pass": "✅ VERIFICATION PASSED: Coherence threshold met (Score ≥ 0.40). Assignment authenticated.",
        "ver_fail": "❌ VERIFICATION FAILED: Low semantic alignment (Score < 0.40). Remaining attempts: ",
        "ver_warn": "⚠️ FORMAL WARNING: Maximum 3 attempts exceeded. Potential AI-assisted plagiarism flagged — Assignment VOIDED (Score: 0).",
        "teacher_title_1": "Teacher Portal &",
        "teacher_title_2": "Grading Studio",
        "teacher_sub": "Confidential spatial workspace to grade student submissions, audit AI vulnerability, and plan lessons.",
        "pwd_title": "🔒 Educator Authentication Required",
        "pwd_label": "Enter Confidential Teacher Password:",
        "btn_login": "Unlock Teacher Portal →",
        "err_pwd": "Invalid password. Hint: veratri2026",
        "teacher_option_label": "Select Operational Feature",
        "teacher_opt1": "AI Grading Assistant (Rubric-Based Evaluation)",
        "teacher_opt2": "Analysis of Assignments (AI Vulnerability Audit)",
        "teacher_opt3": "Lesson Planning Suggestions",
        "teacher_opt4": "Ideas for Creative Tasks (Higher-Order Thinking)",
        "rubric_header": "1. Grading Rubric & Answer Key (Mandatory)",
        "rubric_uploader": "Upload Rubric / Answer Key (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "rubric_placeholder": "Paste grading criteria, point weights, and expected key concepts...",
        "grade_sub_header": "2. Student Work to Grade",
        "grade_sub_uploader": "Upload Student Assignment (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "grade_sub_placeholder": "Paste the student's essay, code explanation, or answer here...",
        "btn_grade": "Grade Submission →",
        "grade_out_header": "### 📊 Automated Grading & Feedback Report",
        "btn_download_report": "Download Grading Report (.txt)",
        "btn_teacher_run": "Run Teacher Analysis →",
        "teacher_out_header": "### 🧭 Educator Advisory Output",
        "ai_key_label": "OpenAI API Key (Optional)",
        "gemini_key_label": "Gemini API Key (Optional - Handwritten OCR)",
        "badge_authenticated": "🔒 Authenticated as Educator",
        "btn_logout": "Logout",
        "feat1_title": "Material Grounded",
        "feat1_sub": "Zero external guessing",
        "feat2_title": "Minimal Hints",
        "feat2_sub": "Earn your own insight",
        "feat3_title": "Multimodal Shield",
        "feat3_sub": "OCR + Speech + Cosine",
        "feat4_title": "AI Grading Suite",
        "feat4_sub": "Rubric-aligned scoring",
        "status_engine_live": "🟢 Live GPT-4o-Mini",
        "status_engine_mock": "🟡 Demo Sandbox Mode"
    },
    "Indonesian": {
        "pill_badge": "✦ Mesin Spasial Liquid Glass • VERA-TRI",
        "title_line1": "Berpikir Kritis di",
        "title_line2": "Setiap Momen",
        "subtitle": "Mesin Socratic Box 3D berbasis materi dan bernada sinis untuk integritas kurikulum, verifikasi otentisitas multimodal, dan penilaian otomatis.",
        "role_label": "Peran Operasional",
        "role_student": "Mode Siswa (Socratic Sandbox)",
        "role_teacher": "Mode Guru (Portal Terproteksi)",
        "theme_label": "Tema Visual",
        "lang_label": "Bahasa Antarmuka",
        "tab_sandbox": "📝 Socratic Sandbox",
        "tab_verify": "🎙️ Verifikasi Esai-Suara",
        "mat_header": "1. Materi Pembelajaran (Batas Konteks Wajib)",
        "mat_caption": "Unggah atau tempel materi. Evaluasi dibatasi secara ketat pada batasan ini.",
        "mat_uploader": "Unggah Berkas Referensi (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "mat_placeholder": "Wajib: Unggah berkas atau tempel materi untuk membatasi ruang lingkup AI...",
        "sub_header": "2. Jawaban / Pertanyaan Siswa",
        "sub_caption": "Kirimkan jawaban atau pertanyaan Anda untuk mendapatkan evaluasi yang tegas.",
        "sub_uploader": "Unggah Berkas Jawaban (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "sub_placeholder": "Tuliskan jawaban, esai, atau pertanyaan Anda di sini...",
        "btn_evaluate": "Kirim untuk Evaluasi Sokratik →",
        "btn_demo": "✨ Muat Contoh Materi & Jawaban",
        "verdict_title": "### 📦 Hasil Evaluasi Socratic Box",
        "err_no_mat": "Kesalahan: Materi pembelajaran wajib diisi untuk menentukan batas konteks.",
        "err_no_sub": "Mohon masukkan jawaban atau pertanyaan Anda sebelum melakukan evaluasi.",
        "verify_header": "Mesin Validasi Otentisitas Esai & Suara",
        "verify_desc": "Unggah dokumen atau foto tugas Anda, lalu buktikan pemahaman melalui ringkasan tertulis atau penjelasan lisan menggunakan TF-IDF Cosine Similarity.",
        "orig_step": "Langkah 1: Tugas Asli (Dokumen atau Foto)",
        "orig_uploader": "Unggah Tugas (.txt, .md, .pdf, .docx, .xlsx, .csv, .png, .jpg, .jpeg)",
        "photo_mode_label": "Mode Ekstraksi Foto",
        "photo_mode_printed": "Cetakan / Ketikan (Tesseract OCR)",
        "photo_mode_handwritten": "Tulisan Tangan (Gemini Vision AI)",
        "orig_placeholder": "Teks tugas lengkap hasil ekstraksi atau tempelan (dapat ditinjau/diedit sebelum validasi)...",
        "sum_step": "Langkah 2: Ringkasan Tertulis atau Penjelasan Lisan",
        "input_mode_label": "Metode Input Ringkasan",
        "input_mode_manual": "Input Teks Manual",
        "input_mode_voice": "Rekaman Suara (Tombol Mulai/Berhenti)",
        "spoken_lang_label": "Bahasa Lisan",
        "quiet_room_notice": "🔇 **Pengingat Ruangan Tenang:** Harap rekam ringkasan lisan Anda di ruangan yang tenang dan bebas bising serta berbicara dengan jelas agar transkripsi akurat.",
        "transcribed_label": "Hasil Transkripsi / Ringkasan (Tinjau sebelum validasi):",
        "sum_placeholder": "Tuliskan ringkasan singkat pekerjaan Anda atau rekam penjelasan suara di atas...",
        "btn_verify": "Uji Skor Koherensi →",
        "btn_reset": "🔄 Reset Percobaan & Audio",
        "ver_pass": "✅ VERIFIKASI BERHASIL: Ambang batas koherensi terpenuhi (Skor ≥ 0,40). Tugas terautentikasi.",
        "ver_fail": "❌ VERIFIKASI GAGAL: Keselarasan semantik rendah (Skor < 0,40). Sisa percobaan: ",
        "ver_warn": "⚠️ PERINGATAN RESMI: Batas maksimal 3 percobaan terlampaui. Terdeteksi potensi plagiarisme AI — Tugas DIBATALKAN (Skor: 0).",
        "teacher_title_1": "Portal Guru &",
        "teacher_title_2": "Studio Penilaian",
        "teacher_sub": "Ruang kerja spasial rahasia untuk menilai tugas siswa secara otomatis, audit kerentanan AI, dan perencanaan ajar.",
        "pwd_title": "🔒 Otentikasi Pendidik Diperlukan",
        "pwd_label": "Masukkan Kata Sandi Rahasia Guru:",
        "btn_login": "Buka Portal Guru →",
        "err_pwd": "Kata sandi salah. Petunjuk: veratri2026",
        "teacher_option_label": "Pilih Fitur Operasional",
        "teacher_opt1": "Asisten Penilaian AI (Evaluasi Berbasis Rubrik)",
        "teacher_opt2": "Analisis Tugas (Audit Kerentanan AI)",
        "teacher_opt3": "Saran Perencanaan Pembelajaran",
        "teacher_opt4": "Ide Tugas Kreatif (Berpikir Tingkat Tinggi / HOTS)",
        "rubric_header": "1. Rubrik Penilaian & Kunci Jawaban (Wajib)",
        "rubric_uploader": "Unggah Rubrik / Kunci Jawaban (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "rubric_placeholder": "Tempel kriteria penilaian, bobot poin, dan konsep kunci yang diharapkan...",
        "grade_sub_header": "2. Jawaban Siswa yang Akan Dinilai",
        "grade_sub_uploader": "Unggah Berkas Tugas Siswa (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "grade_sub_placeholder": "Tempel esai atau jawaban siswa di sini...",
        "btn_grade": "Nilai Jawaban Siswa →",
        "grade_out_header": "### 📊 Laporan Penilaian & Umpan Balik Otomatis",
        "btn_download_report": "Unduh Laporan Nilai (.txt)",
        "btn_teacher_run": "Jalankan Analisis Guru →",
        "teacher_out_header": "### 🧭 Hasil Rekomendasi Pendidik",
        "ai_key_label": "Kunci API OpenAI (Opsional)",
        "gemini_key_label": "Kunci API Gemini (Opsional - OCR Tulisan Tangan)",
        "badge_authenticated": "🔒 Terautentikasi sebagai Pendidik",
        "btn_logout": "Keluar",
        "feat1_title": "Berbasis Materi",
        "feat1_sub": "Tanpa asumsi eksternal",
        "feat2_title": "Petunjuk Minimal",
        "feat2_sub": "Temukan jawaban mandiri",
        "feat3_title": "Perisai Multimodal",
        "feat3_sub": "OCR + Suara + Kosinus",
        "feat4_title": "Asisten Penilaian",
        "feat4_sub": "Skor sesuai rubrik",
        "status_engine_live": "🟢 GPT-4o-Mini Aktif",
        "status_engine_mock": "🟡 Mode Simulasi Demo"
    },
    "Javanese": {
        "pill_badge": "✦ Mesin Spasial Liquid Glass • VERA-TRI",
        "title_line1": "Mikir Jero ing",
        "title_line2": "Saben Wektu",
        "subtitle": "Mesin Socratic Box 3D adhedhasar materi lan sipat sinis kanggo integritas kurikulum, verifikasi otentisitas multimodal, lan biji otomatis.",
        "role_label": "Peran Operasional",
        "role_student": "Mode Siswa (Socratic Sandbox)",
        "role_teacher": "Mode Guru (Portal Kunci)",
        "theme_label": "Tema Visual",
        "lang_label": "Basa Antarmuka",
        "tab_sandbox": "📝 Socratic Sandbox",
        "tab_verify": "🎙️ Verifikasi Esai-Swara",
        "mat_header": "1. Materi Piwulangan (Wajib Dadi Watesan)",
        "mat_caption": "Unggah utawa tempel materi. Evaluasi dibatesi kanthi kenceng ing watesan iki.",
        "mat_uploader": "Unggah Berkas Referensi (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "mat_placeholder": "Wajib: Unggah berkas utawa tempel materi kanggo mbatesi ruang lingkup AI...",
        "sub_header": "2. Wangsulan / Pitakon Siswa",
        "sub_caption": "Kirim wangsulan utawa pitakon sampeyan kanggo nampa evaluasi sing tegas.",
        "sub_uploader": "Unggah Berkas Wangsulan (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "sub_placeholder": "Tulis wangsulan, esai, utawa pitakon sampeyan ing kene...",
        "btn_evaluate": "Kirim kanggo Evaluasi Sokratik →",
        "btn_demo": "✨ Muat Tuladha Materi & Wangsulan",
        "verdict_title": "### 📦 Hasil Evaluasi Socratic Box",
        "err_no_mat": "Luput: Materi piwulangan wajib diisi kanggo nemtokake watesan konteks.",
        "err_no_sub": "Nyuwun tulung lebokake wangsulan utawa pitakon sadurunge evaluasi.",
        "verify_header": "Mesin Validasi Otentisitas Esai & Swara",
        "verify_desc": "Unggah dokumen utawa foto tugas sampeyan, banjur buktiake pangerten lumantar ringkesan tulisan utawa andharan lisan nganggo TF-IDF Cosine Similarity.",
        "orig_step": "Langkah 1: Tugas Asli (Dokumen utawa Foto)",
        "orig_uploader": "Unggah Tugas (.txt, .md, .pdf, .docx, .xlsx, .csv, .png, .jpg, .jpeg)",
        "photo_mode_label": "Mode Ekstraksi Foto",
        "photo_mode_printed": "Cithakan / Ketikan (Tesseract OCR)",
        "photo_mode_handwritten": "Tulisan Tangan (Gemini Vision AI)",
        "orig_placeholder": "Teks tugas lengkap asil ekstraksi utawa tempelan (saged dipunpriksa/diedit sadurunge validasi)...",
        "sum_step": "Langkah 2: Ringkesan Tertulis utawa Andharan Lisan",
        "input_mode_label": "Cara Input Ringkesan",
        "input_mode_manual": "Input Teks Manual",
        "input_mode_voice": "Rekaman Swara (Tombol Wiwit/Mandheg)",
        "spoken_lang_label": "Basa Lisan",
        "quiet_room_notice": "🔇 **Pènget Papan Sepi:** Nyuwun tulung rekam ringkesan lisan sampeyan ing ruangan ingkang sepi lan boten rame supados transkripsi akurat.",
        "transcribed_label": "Asil Transkripsi / Ringkesan (Priksa sadurunge validasi):",
        "sum_placeholder": "Tulis ringkesan cekak gaweyan sampeyan utawa rekam andharan swara ing ndhuwur...",
        "btn_verify": "Uji Skor Koherensi →",
        "btn_reset": "🔄 Reset Nyoba & Audio",
        "ver_pass": "✅ VERIFIKASI HASIL: Watesan koherensi kasil (Skor ≥ 0,40). Tugas terverifikasi.",
        "ver_fail": "❌ VERIFIKASI LUPUT: Keselarasan semantik cendhek (Skor < 0,40). Sisa nyoba: ",
        "ver_warn": "⚠️ PERINGATAN RESMI: Wates maksimal 3 nyoba sampun telas. Potensi plagiarisme AI terdeteksi — Tugas DIBATALAKE (Skor: 0).",
        "teacher_title_1": "Portal Guru &",
        "teacher_title_2": "Studio Biji AI",
        "teacher_sub": "Papan wadi kanggo mbiji tugas siswa kanthi otomatis, audit karentanan AI, lan rencana piwulangan.",
        "pwd_title": "🔒 Otentikasi Pendidik Dipunbutuhake",
        "pwd_label": "Lebokake Sandi Wadi Guru:",
        "btn_login": "Muka Portal Guru →",
        "err_pwd": "Sandi wadi salah. Pituduh: veratri2026",
        "teacher_option_label": "Pilih Fitur Operasional",
        "teacher_opt1": "Asisten Biji AI (Evaluasi Adhedhasar Rubrik)",
        "teacher_opt2": "Analisis Tugas (Audit Karentanan AI)",
        "teacher_opt3": "Saran Perencanaan Piwulangan",
        "teacher_opt4": "Ide Tugas Kreatif (Mikir Tingkat Tinggi / HOTS)",
        "rubric_header": "1. Rubrik Biji & Kunci Wangsulan (Wajib)",
        "rubric_uploader": "Unggah Rubrik / Kunci Wangsulan (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "rubric_placeholder": "Tempel kriteria biji, bobot poin, lan konsep utama sing dikarepake...",
        "grade_sub_header": "2. Wangsulan Siswa sing Arep Dibiji",
        "grade_sub_uploader": "Unggah Berkas Tugas Siswa (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "grade_sub_placeholder": "Tempel esai utawa wangsulan siswa ing kene...",
        "btn_grade": "Biji Wangsulan Siswa →",
        "grade_out_header": "### 📊 Laporan Biji & Evaluasi Otomatis",
        "btn_download_report": "Undhuh Laporan Biji (.txt)",
        "btn_teacher_run": "Jalanake Analisis Guru →",
        "teacher_out_header": "### 🧭 Hasil Rekomendasi Pendidik",
        "ai_key_label": "Kunci API OpenAI (Opsional)",
        "gemini_key_label": "Kunci API Gemini (Opsional - OCR Tulisan Tangan)",
        "badge_authenticated": "🔒 Terautentikasi minangka Pendidik",
        "btn_logout": "Metu",
        "feat1_title": "Adhedhasar Materi",
        "feat1_sub": "Ora ngira-ngira dhewe",
        "feat2_title": "Pituduh Cekak",
        "feat2_sub": "Golek wangsulan mandhiri",
        "feat3_title": "Tameng Multimodal",
        "feat3_sub": "OCR + Swara + Kosinus",
        "feat4_title": "Asisten Biji AI",
        "feat4_sub": "Biji manut rubrik",
        "status_engine_live": "🟢 GPT-4o-Mini Aktif",
        "status_engine_mock": "🟡 Mode Simulasi Demo"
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
    page_title="VERA-TRI | Spatial Socratic Box",
    page_icon="🔮",
    layout="wide"
)

defaults = {
    "theme_mode": "☀️ Spatial Sky (Light)",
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
# iOS Liquid Glass & High-Contrast Specular Border CSS Engine
# ---------------------------------------------------------
is_dark = st.session_state.theme_mode == "🌙 Spatial Midnight (Dark)"

if is_dark:
    sky_gradient = "radial-gradient(circle at 82% 12%, #2E1065 0%, #0F172A 46%, #040711 100%)"
    glass_surface = "rgba(15, 23, 42, 0.80)"
    glass_card = "rgba(30, 41, 59, 0.68)"
    glass_sidebar = "rgba(11, 17, 32, 0.86)"
    specular_border = "rgba(255, 255, 255, 0.22)"
    focus_border = "#A855F7"
    shadow_3d = "0 20px 45px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.24)"
    text_primary = "#F8FAFC"
    text_secondary = "#CBD5E1"
    hero_text = "#FFFFFF"
    hero_sub = "#E2E8F0"
    placeholder_color = "#94A3B8"
    pill_bg = "linear-gradient(135deg, #FFFFFF 0%, #E0E7FF 100%)"
    pill_text = "#0F172A"
    accent_word_grad = "linear-gradient(120deg, #C4B5FD 0%, #F472B6 50%, #FBBF24 100%)"
    color_scheme = "dark"
else:
    sky_gradient = "linear-gradient(155deg, #164E87 0%, #2B72B8 38%, #7CC0E8 74%, #FDE4B8 100%)"
    glass_surface = "rgba(255, 255, 255, 0.88)"
    glass_card = "rgba(255, 255, 255, 0.72)"
    glass_sidebar = "rgba(255, 255, 255, 0.88)"
    specular_border = "rgba(255, 255, 255, 0.92)"
    focus_border = "#4F46E5"
    shadow_3d = "0 18px 40px rgba(15, 45, 85, 0.16), inset 0 1.5px 1px rgba(255, 255, 255, 1)"
    text_primary = "#0F172A"
    text_secondary = "#334155"
    hero_text = "#FFFFFF"
    hero_sub = "#F8FAFC"
    placeholder_color = "#64748B"
    pill_bg = "linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%)"
    pill_text = "#0F172A"
    accent_word_grad = "linear-gradient(120deg, #FEF08A 0%, #FBCFE8 55%, #FFFFFF 100%)"
    color_scheme = "light"

st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {{
        color-scheme: {color_scheme};
    }}

    @keyframes floatSlow {{
        0%, 100% {{ transform: translate3d(0, 0px, 0); }}
        50% {{ transform: translate3d(0, -6px, 0); }}
    }}

    @keyframes auroraFlow {{
        0% {{ transform: translate3d(-2%, 0%, 0) scale(1.02); opacity: 0.85; }}
        50% {{ transform: translate3d(2%, -1.5%, 0) scale(1.05); opacity: 1; }}
        100% {{ transform: translate3d(-2%, 0%, 0) scale(1.02); opacity: 0.85; }}
    }}

    @keyframes fadeSlideUp {{
        from {{ opacity: 0; transform: translate3d(0, 14px, 0); }}
        to {{ opacity: 1; transform: translate3d(0, 0, 0); }}
    }}

    .stApp, [data-testid="stAppViewContainer"] {{
        background: {sky_gradient} !important;
        background-attachment: fixed !important;
        color: {text_primary} !important;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }}

    [data-testid="stHeader"] {{
        background: transparent !important;
    }}

    .aurora-ribbon-container {{
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }}
    .aurora-svg {{
        width: 112%;
        height: 112%;
        margin-left: -4%;
        animation: auroraFlow 16s ease-in-out infinite;
        filter: blur(20px);
        will-change: transform, opacity;
    }}

    .block-container {{
        position: relative;
        z-index: 2;
        padding-top: 2.2rem !important;
        animation: fadeSlideUp 0.6s cubic-bezier(0.22, 1, 0.36, 1);
    }}

    section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {{
        background: {glass_sidebar} !important;
        backdrop-filter: blur(28px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(28px) saturate(180%) !important;
        border-right: 1px solid {specular_border} !important;
        box-shadow: {shadow_3d} !important;
    }}

    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stApp p, .stApp span, .stApp label, .stApp li,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] strong,
    [data-testid="stCaptionContainer"] {{
        color: {text_primary} !important;
    }}

    .ios-pill-badge {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 7px 18px;
        border-radius: 999px;
        background: rgba(15, 23, 42, 0.38);
        border: 1px solid rgba(255, 255, 255, 0.45);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.18), inset 0 1px 0 rgba(255,255,255,0.4);
        font-size: 0.82rem;
        font-weight: 700;
        color: #FFFFFF !important;
        margin-bottom: 1rem;
        animation: floatSlow 5s ease-in-out infinite;
    }}

    .hero-headline {{
        font-size: 3.1rem;
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -0.03em;
        color: {hero_text} !important;
        text-shadow: 0 4px 24px rgba(15, 23, 42, 0.28);
        margin-bottom: 0.65rem;
    }}

    .hero-headline-accent {{
        background: {accent_word_grad};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        filter: drop-shadow(0 2px 10px rgba(15, 23, 42, 0.22));
    }}

    .hero-subcopy {{
        font-size: 1.04rem;
        line-height: 1.6;
        color: {hero_sub} !important;
        text-shadow: 0 2px 14px rgba(15, 23, 42, 0.35);
        max-width: 700px;
        margin-bottom: 1.6rem;
        font-weight: 500;
    }}

    .spatial-card-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 14px;
        margin-bottom: 1.8rem;
    }}

    .spatial-glass-card {{
        background: {glass_surface};
        backdrop-filter: blur(26px) saturate(180%);
        -webkit-backdrop-filter: blur(26px) saturate(180%);
        border: 1px solid {specular_border};
        border-radius: 22px;
        padding: 15px 18px;
        box-shadow: {shadow_3d};
        transition: transform 0.32s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.32s ease;
        display: flex;
        align-items: center;
        gap: 13px;
    }}

    .spatial-glass-card:hover {{
        transform: translate3d(0, -5px, 0) scale(1.015);
        box-shadow: 0 24px 48px rgba(15, 23, 42, 0.24), inset 0 1.5px 1px rgba(255, 255, 255, 0.9);
    }}

    .spatial-icon-orb {{
        width: 44px;
        height: 44px;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.22), rgba(168, 85, 247, 0.22));
        border: 1px solid {specular_border};
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
        box-shadow: 0 6px 14px rgba(15, 23, 42, 0.12);
        flex-shrink: 0;
    }}

    .spatial-card-title {{
        font-weight: 700;
        font-size: 0.94rem;
        color: {text_primary} !important;
        margin: 0 0 2px 0;
    }}

    .spatial-card-sub {{
        font-size: 0.79rem;
        color: {text_secondary} !important;
        margin: 0;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        background: {glass_card} !important;
        backdrop-filter: blur(22px) !important;
        border: 1px solid {specular_border} !important;
        border-radius: 999px !important;
        padding: 5px !important;
        gap: 6px !important;
        box-shadow: {shadow_3d} !important;
        width: fit-content;
    }}
    button[data-baseweb="tab"] {{
        border-radius: 999px !important;
        padding: 8px 22px !important;
        background: transparent !important;
        color: {text_primary} !important;
        font-weight: 700 !important;
        transition: all 0.28s cubic-bezier(0.22, 1, 0.36, 1) !important;
        border: none !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background: {pill_bg} !important;
        color: {pill_text} !important;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.16) !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] p {{
        color: {pill_text} !important;
    }}
    [data-baseweb="tab-highlight"] {{
        display: none !important;
    }}

    div[data-baseweb="textarea"], div[data-baseweb="input"] {{
        background: {glass_surface} !important;
        backdrop-filter: blur(26px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(26px) saturate(180%) !important;
        border: 1.5px solid {specular_border} !important;
        border-radius: 18px !important;
        box-shadow: {shadow_3d} !important;
        transition: border-color 0.25s ease, box-shadow 0.25s ease, transform 0.25s ease !important;
        overflow: hidden !important;
    }}
    div[data-baseweb="textarea"]:focus-within, div[data-baseweb="input"]:focus-within {{
        border-color: {focus_border} !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.25), {shadow_3d} !important;
        transform: translate3d(0, -1px, 0);
    }}
    .stTextArea textarea, .stTextInput input {{
        background: transparent !important;
        color: {text_primary} !important;
        caret-color: {text_primary} !important;
        border: none !important;
        padding: 14px 16px !important;
        font-size: 0.96rem !important;
        line-height: 1.55 !important;
    }}
    .stTextArea textarea::placeholder, .stTextInput input::placeholder {{
        color: {placeholder_color} !important;
        opacity: 1 !important;
    }}

    div[data-baseweb="select"] > div {{
        background: {glass_surface} !important;
        backdrop-filter: blur(22px) !important;
        color: {text_primary} !important;
        border: 1.5px solid {specular_border} !important;
        border-radius: 16px !important;
        box-shadow: {shadow_3d} !important;
    }}
    div[data-baseweb="select"] span, div[data-baseweb="select"] svg {{
        color: {text_primary} !important;
        fill: {text_primary} !important;
    }}
    ul[data-baseweb="menu"] {{
        background: {glass_surface} !important;
        backdrop-filter: blur(28px) !important;
        border: 1px solid {specular_border} !important;
        border-radius: 16px !important;
        box-shadow: {shadow_3d} !important;
    }}
    ul[data-baseweb="menu"] li {{
        color: {text_primary} !important;
    }}

    [data-testid="stFileUploaderDropzone"] {{
        background: {glass_surface} !important;
        backdrop-filter: blur(24px) !important;
        border: 1.5px dashed {focus_border} !important;
        border-radius: 18px !important;
        box-shadow: {shadow_3d} !important;
        transition: transform 0.28s ease, border-color 0.28s ease !important;
    }}
    [data-testid="stFileUploaderDropzone"]:hover {{
        transform: translate3d(0, -2px, 0);
    }}
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] div {{
        color: {text_primary} !important;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background: {pill_bg} !important;
        color: {pill_text} !important;
        border-radius: 999px !important;
        border: 1px solid {specular_border} !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12) !important;
    }}

    .stButton > button, .stDownloadButton > button {{
        background: {pill_bg} !important;
        color: {pill_text} !important;
        border: 1px solid rgba(255, 255, 255, 0.95) !important;
        border-radius: 999px !important;
        padding: 0.72rem 1.9rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.01em !important;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.18), inset 0 1.5px 1px #FFFFFF !important;
        transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease !important;
    }}
    .stButton > button p, .stDownloadButton > button p {{
        color: {pill_text} !important;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        transform: translate3d(0, -3px, 0) scale(1.02);
        box-shadow: 0 16px 32px rgba(15, 23, 42, 0.26) !important;
    }}

    .stAlert {{
        background: {glass_surface} !important;
        backdrop-filter: blur(28px) saturate(180%) !important;
        border: 1.5px solid {specular_border} !important;
        border-radius: 20px !important;
        box-shadow: {shadow_3d} !important;
    }}
    .stAlert p, .stAlert span, .stAlert li {{
        color: {text_primary} !important;
    }}

    .telemetry-box {{
        background: {glass_card};
        border: 1px solid {specular_border};
        border-radius: 14px;
        padding: 10px 14px;
        font-size: 0.80rem;
        margin-top: 10px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.08);
    }}
    </style>

    <!-- 3D Luminous Flowing Aurora Silk Ribbon SVG -->
    <div class="aurora-ribbon-container">
        <svg class="aurora-svg" viewBox="0 0 1440 900" fill="none" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none">
            <defs>
                <linearGradient id="ribbonGrad1" x1="0%" y1="80%" x2="100%" y2="15%">
                    <stop offset="0%" stop-color="#FDE047" stop-opacity="0.72"/>
                    <stop offset="35%" stop-color="#F472B6" stop-opacity="0.68"/>
                    <stop offset="70%" stop-color="#818CF8" stop-opacity="0.72"/>
                    <stop offset="100%" stop-color="#38BDF8" stop-opacity="0.78"/>
                </linearGradient>
                <linearGradient id="ribbonGrad2" x1="10%" y1="90%" x2="95%" y2="10%">
                    <stop offset="0%" stop-color="#FB923C" stop-opacity="0.62"/>
                    <stop offset="50%" stop-color="#E879F9" stop-opacity="0.62"/>
                    <stop offset="100%" stop-color="#60A5FA" stop-opacity="0.68"/>
                </linearGradient>
            </defs>
            <path d="M-120,760 C220,720 420,420 760,410 C1080,400 1240,180 1560,60 L1560,240 C1240,360 1080,560 760,570 C420,580 220,840 -120,880 Z" fill="url(#ribbonGrad1)"/>
            <path d="M-120,810 C250,760 460,470 790,460 C1110,450 1270,230 1560,110 L1560,210 C1270,330 1110,530 790,540 C460,550 250,820 -120,860 Z" fill="url(#ribbonGrad2)"/>
        </svg>
    </div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Sidebar Configuration & Language Switcher
# ---------------------------------------------------------
st.sidebar.title("🔮 VERA-TRI Spatial")
st.sidebar.caption("Socratic Box, Speech Auth & Grading Suite")

theme_choice = st.sidebar.radio(
    "🎨 " + TRANSLATIONS[st.session_state.selected_lang]["theme_label"],
    ["☀️ Spatial Sky (Light)", "🌙 Spatial Midnight (Dark)"],
    index=1 if is_dark else 0
)
if theme_choice != st.session_state.theme_mode:
    st.session_state.theme_mode = theme_choice
    st.rerun()

lang_choice = st.sidebar.selectbox(
    "🌐 " + TRANSLATIONS[st.session_state.selected_lang]["lang_label"],
    ["English", "Indonesian", "Javanese"],
    index=["English", "Indonesian", "Javanese"].index(st.session_state.selected_lang)
)
if lang_choice != st.session_state.selected_lang:
    st.session_state.selected_lang = lang_choice
    st.rerun()

t = TRANSLATIONS[st.session_state.selected_lang]

role_choice = st.sidebar.radio(
    "⚙️ " + t["role_label"],
    [t["role_student"], t["role_teacher"]]
)

api_key_input = st.sidebar.text_input(t["ai_key_label"], type="password")
gemini_key_input = st.sidebar.text_input(t["gemini_key_label"], type="password")

active_openai_key = api_key_input or os.environ.get("OPENAI_API_KEY")
engine_badge = t["status_engine_live"] if (HAS_OPENAI and active_openai_key) else t["status_engine_mock"]

st.sidebar.markdown(f"""
    <div class="telemetry-box">
        <strong>System Telemetry</strong><br>
        • Tutor Engine: {engine_badge}<br>
        • Language: <strong>{st.session_state.selected_lang}</strong><br>
        • Docs & OCR: PDF, DOCX, XLSX, IMG<br>
        • Audio: 16kHz PyAV + 20s Chunks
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
# Reusable Spatial Feature Strip Component
# ---------------------------------------------------------
def render_spatial_feature_strip(t_dict):
    st.markdown(f"""
        <div class="spatial-card-grid">
            <div class="spatial-glass-card">
                <div class="spatial-icon-orb">📚</div>
                <div>
                    <p class="spatial-card-title">{t_dict["feat1_title"]}</p>
                    <p class="spatial-card-sub">{t_dict["feat1_sub"]}</p>
                </div>
            </div>
            <div class="spatial-glass-card">
                <div class="spatial-icon-orb">🧊</div>
                <div>
                    <p class="spatial-card-title">{t_dict["feat2_title"]}</p>
                    <p class="spatial-card-sub">{t_dict["feat2_sub"]}</p>
                </div>
            </div>
            <div class="spatial-glass-card">
                <div class="spatial-icon-orb">🛡️</div>
                <div>
                    <p class="spatial-card-title">{t_dict["feat3_title"]}</p>
                    <p class="spatial-card-sub">{t_dict["feat3_sub"]}</p>
                </div>
            </div>
            <div class="spatial-glass-card">
                <div class="spatial-icon-orb">✨</div>
                <div>
                    <p class="spatial-card-title">{t_dict["feat4_title"]}</p>
                    <p class="spatial-card-sub">{t_dict["feat4_sub"]}</p>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# STUDENT MODE INTERFACE
# ---------------------------------------------------------
if role_choice == t["role_student"]:
    st.markdown(f"""
        <div class="ios-pill-badge">{t["pill_badge"]}</div>
        <div class="hero-headline">{t["title_line1"]}<br><span class="hero-headline-accent">{t["title_line2"]}</span></div>
        <div class="hero-subcopy">{t["subtitle"]}</div>
    """, unsafe_allow_html=True)

    render_spatial_feature_strip(t)

    tab1, tab2 = st.tabs([t["tab_sandbox"], t["tab_verify"]])

    # ---------------------------------------------------------
    # TAB 1: SOCRATIC SANDBOX
    # ---------------------------------------------------------
    with tab1:
        if st.button(t["btn_demo"], key="load_demo_btn"):
            preset = SAMPLE_PRESETS[st.session_state.selected_lang]
            st.session_state.demo_mat = preset["material"]
            st.session_state.demo_sub = preset["submission"]

        st.subheader(t["mat_header"])
        st.caption(t["mat_caption"])

        mat_file = st.file_uploader(t["mat_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="stu_mat")
        mat_text = read_uploaded_file(mat_file) if mat_file else st.session_state.demo_mat

        learning_material = st.text_area(
            "Materi / Reference Text:",
            value=mat_text,
            height=150,
            placeholder=t["mat_placeholder"]
        )

        st.subheader(t["sub_header"])
        st.caption(t["sub_caption"])

        sub_file = st.file_uploader(t["sub_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="stu_sub")
        sub_text = read_uploaded_file(sub_file) if sub_file else st.session_state.demo_sub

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
            height=150,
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
                        with st.spinner("Converting to 16kHz WAV & transcribing 20s chunks..."):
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
            st.markdown(f"#### Cosine Similarity Score: **{st.session_state.verify_score:.4f}** (Threshold: ≥ 0.40)")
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
    st.markdown(f"""
        <div class="ios-pill-badge">{t["pill_badge"]}</div>
        <div class="hero-headline">{t["teacher_title_1"]}<br><span class="hero-headline-accent">{t["teacher_title_2"]}</span></div>
        <div class="hero-subcopy">{t["teacher_sub"]}</div>
    """, unsafe_allow_html=True)

    render_spatial_feature_strip(t)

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
            [t["teacher_opt1"], t["teacher_opt2"], t["teacher_opt3"], t["teacher_opt4"]]
        )

        # -----------------------------------------------------
        # OPTION 1: AI GRADING ASSISTANT
        # -----------------------------------------------------
        if teacher_option == t["teacher_opt1"]:
            st.subheader(t["rubric_header"])
            rub_file = st.file_uploader(t["rubric_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="rub_file")
            rub_text = read_uploaded_file(rub_file) if rub_file else ""
            rubric_input = st.text_area(
                "Rubric / Key:",
                value=rub_text,
                height=130,
                placeholder=t["rubric_placeholder"]
            )

            st.subheader(t["grade_sub_header"])
            gsub_file = st.file_uploader(t["grade_sub_uploader"], type=["txt", "md", "pdf", "docx", "xlsx", "csv"], key="gsub_file")
            gsub_text = read_uploaded_file(gsub_file) if gsub_file else ""
            grade_sub_input = st.text_area(
                "Student Submission:",
                value=gsub_text,
                height=150,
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
