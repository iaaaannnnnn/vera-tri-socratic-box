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
        "ai_check_header": "Analisis Pola Tulisan AI ing Tugas Siswa",
        "ai_check_uploader": "Unggah tugas siswa (.txt, .md, .pdf, .docx, .xlsx, .csv):",
        "ai_check_placeholder": "Tempel teks siswa ing kene kanggo mriksa variasi ukara, frasa generik khas AI, lan jerone panalaran...",
        "btn_ai_check": "Jalankan Cek Pola AI →",
        "ai_check_out_header": "### Laporan Analisis Pola Tulisan AI",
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
        "rubric_header": "01 / RUBRIK BIJI & KUNCI WANGSULAN (WAJIB)",
        "rubric_uploader": "Unggah Rubrik / Kunci Wangsulan (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "rubric_placeholder": "Tempel kriteria biji, bobot poin, lan konsep utama sing dikarepake...",
        "grade_sub_header": "02 / WANGSULAN SISWA SING AREP DIBIJI",
        "grade_sub_uploader": "Unggah Berkas Tugas Siswa (.txt, .md, .pdf, .docx, .xlsx, .csv)",
        "grade_sub_placeholder": "Tempel esai utawa wangsulan siswa ing kene...",
        "btn_grade": "Jalanake Evaluasi Rubrik →",
        "gra
