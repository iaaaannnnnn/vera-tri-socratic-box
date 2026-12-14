import os
import io
import wave
import tempfile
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
            # Printed / Typed mode using Tesseract OCR with Grayscale + Thresholding + --oem 3 --psm 6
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

            # Flush remaining resampler & encoder buffers
            for r_frame in resampler.resample(None):
                for
