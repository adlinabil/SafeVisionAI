import os
import sqlite3
import threading
import time
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st

try:
    import av
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    WEBRTC_AVAILABLE = True
except Exception:
    WEBRTC_AVAILABLE = False

from ai_engine import APDDetector
from database import DatabaseManager


class StreamMonitorState:
    """Menyimpan status pemantauan live stream secara thread-safe untuk WebRTC."""

    def __init__(self):
        self.lock = threading.Lock()
        self.infer_lock = threading.Lock()
        self.last_log_time = {"no-helmet": 0.0, "no-vest": 0.0}
        self.session_saved = 0
        self.fps = 0.0
        self.prev_time = 0.0
        self.current_violations: list[str] = []
        self.last_saved_at = 0.0
        self.conf_threshold = 0.25
        self.cooldown_sec = 5

# --- PENGATURAN HALAMAN ---
st.set_page_config(
    page_title="SafeVision AI - K3 Monitoring",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS (DESAIN MODERN UNTUK PRESENTASI UAS) ---
st.markdown(
    """
    <style>
    /* Layout Padding */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }

    /* Teks Gradasi Modern */
    .gradient-text {
        background: linear-gradient(90deg, #00C6FF 0%, #3A7BD5 55%, #00D2FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        line-height: 1.15;
        margin-bottom: 0.25rem;
    }

    /* Banner Header Halaman */
    .page-banner {
        background: linear-gradient(135deg, rgba(22, 27, 38, 0.95) 0%, rgba(18, 32, 56, 0.9) 100%);
        border: 1px solid rgba(0, 198, 255, 0.22);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }
    .page-banner h1 {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        color: #F8FAFC;
    }
    .page-banner p {
        margin: 0;
        color: #94A3B8;
        font-size: 0.95rem;
    }

    /* Badge / Pill */
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 12px;
    }
    .tech-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(0, 198, 255, 0.12);
        color: #7DD3FC;
        border: 1px solid rgba(0, 198, 255, 0.28);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }

    /* Kartu Fitur di Halaman Login */
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 14px;
        margin-top: 18px;
    }
    .feature-card {
        background: linear-gradient(145deg, #151A25, #1B2232);
        border: 1px solid #2A3246;
        border-radius: 14px;
        padding: 16px 18px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .feature-card:hover {
        transform: translateY(-2px);
        border-color: rgba(0, 198, 255, 0.45);
    }
    .feature-card h4 {
        margin: 0 0 6px 0;
        font-size: 0.98rem;
        color: #F1F5F9;
    }
    .feature-card p {
        margin: 0;
        font-size: 0.85rem;
        color: #94A3B8;
        line-height: 1.45;
    }

    /* Desain Metric Container */
    div[data-testid="metric-container"] {
        background: linear-gradient(145deg, #161B26, #1E2536);
        border: 1px solid #2B344A;
        padding: 16px 20px;
        border-radius: 14px;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.22);
    }

    /* Desain Placeholder Kamera */
    .camera-placeholder {
        border: 2px dashed #3B445B;
        border-radius: 16px;
        padding: 85px 24px;
        text-align: center;
        color: #94A3B8;
        background: radial-gradient(circle at center, #161C2A 0%, #10141E 100%);
        margin-top: 8px;
    }
    .camera-placeholder h3 {
        color: #E2E8F0;
        margin-bottom: 8px;
    }

    /* Badge Jenis Pelanggaran di Galeri */
    .violation-tag-helmet {
        display: inline-block;
        background: rgba(239, 68, 68, 0.16);
        color: #FCA5A5;
        border: 1px solid rgba(239, 68, 68, 0.4);
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .violation-tag-vest {
        display: inline-block;
        background: rgba(245, 158, 11, 0.16);
        color: #FCD34D;
        border: 1px solid rgba(245, 158, 11, 0.4);
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Modifikasi Tombol Primary Streamlit */
    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background: linear-gradient(90deg, #00C6FF 0%, #0072FF 100%);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 10px 24px;
        transition: all 0.25s ease;
    }
    div.stButton > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(0, 114, 255, 0.4);
        border: none;
    }

    /* Footer */
    .app-footer {
        text-align: center;
        color: #64748B;
        margin-top: 56px;
        padding-top: 18px;
        border-top: 1px solid rgba(148, 163, 184, 0.12);
        font-size: 0.82rem;
        line-height: 1.6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- FUNGSI UTILITAS UI & DATA ---
VIOLATION_LABELS = {
    "no-helmet": "🪖 Tanpa Helm (no-helmet)",
    "no-vest": "🦺 Tanpa Rompi (no-vest)",
}


def render_page_banner(title: str, subtitle: str, badges: list[str] | None = None):
    badge_html = ""
    if badges:
        items = "".join(f"<span class='tech-badge'>{b}</span>" for b in badges)
        badge_html = f"<div class='badge-row'>{items}</div>"
    st.markdown(
        f"""
        <div class="page-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_violations_df(db_path: str = "ppe_log.db") -> pd.DataFrame:
    if not os.path.exists(db_path):
        return pd.DataFrame(columns=["id", "timestamp", "violation_type", "image_path"])
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM violations ORDER BY timestamp DESC, id DESC", conn)
    except Exception:
        df = pd.DataFrame(columns=["id", "timestamp", "violation_type", "image_path"])
    finally:
        conn.close()
    return df


def analyze_static_image(detector: APDDetector, frame: np.ndarray):
    """Menjalankan deteksi untuk foto statis sekaligus merangkum detail tiap objek."""
    annotated_frame = frame.copy()
    results = detector.model.predict(annotated_frame, conf=detector.conf_threshold, verbose=False)

    detections = []
    detected_violations = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = detector.model.names[cls_id]

            if class_name in detector.violation_classes:
                color = (0, 0, 255)
                status = "Pelanggaran"
                detected_violations.append(class_name)
            elif class_name in ("helmet", "vest"):
                color = (0, 200, 83)
                status = "Patuh APD"
            else:
                color = (255, 191, 0)
                status = "Objek Pekerja"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {conf:.2f}"
            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

            detections.append(
                {
                    "Kelas Objek": class_name,
                    "Kategori": status,
                    "Confidence": round(conf * 100, 1),
                }
            )

    unique_violations = sorted(set(detected_violations))
    return annotated_frame, unique_violations, detections


# --- SESSION STATE ---
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False


# ==========================================
# HALAMAN LOGIN
# ==========================================
if not st.session_state["logged_in"]:
    col_left, col_right = st.columns([1.35, 1], gap="large")

    with col_left:
        st.markdown("<div class='gradient-text'>🛡️ SafeVision AI</div>", unsafe_allow_html=True)
        st.markdown(
            "<h4 style='color: #94A3B8; font-weight: 500; margin-top: 0; margin-bottom: 14px;'>"
            "Sistem Cerdas Pemantauan Kepatuhan APD (K3) Berbasis Computer Vision"
            "</h4>",
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="badge-row">
                <span class="tech-badge">⚡ YOLOv8n Custom Model</span>
                <span class="tech-badge">📷 Real-Time OpenCV</span>
                <span class="tech-badge">🗄️ SQLite3 Evidence Log</span>
                <span class="tech-badge">📊 Interactive Analytics</span>
            </div>

            <div class="feature-grid">
                <div class="feature-card">
                    <h4>🎯 Deteksi APD Akurat</h4>
                    <p>Mengidentifikasi pelanggaran <code>no-helmet</code> dan <code>no-vest</code> serta kepatuhan APD secara otomatis.</p>
                </div>
                <div class="feature-card">
                    <h4>📡 Multi-Sumber Kamera</h4>
                    <p>Mendukung pemantauan langsung melalui Webcam internal, IP Camera nirkabel, maupun audit foto statis.</p>
                </div>
                <div class="feature-card">
                    <h4>📸 Bukti Otomatis + Cooldown</h4>
                    <p>Menyimpan tangkapan layar pelanggaran ke folder <code>evidence/</code> dan database dengan jeda anti-duplikasi.</p>
                </div>
                <div class="feature-card">
                    <h4>📈 Analitik & Ekspor CSV</h4>
                    <p>Dilengkapi filter riwayat, visualisasi distribusi & tren waktu, galeri bukti, serta unduh laporan CSV.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("<h3 style='margin-bottom: 2px;'>🔑 Portal Pengawas K3</h3>", unsafe_allow_html=True)
            st.caption("Masuk menggunakan akun administrator untuk mengakses panel pemantauan.")

            with st.form("login_form", clear_on_submit=False):
                username = st.text_input("Username", placeholder="Masukkan username...")
                password = st.text_input("Password", type="password", placeholder="Masukkan password...")
                submitted = st.form_submit_button("Masuk ke Dashboard", type="primary", width="stretch")

                if submitted:
                    if username == "admin" and password == "admin123":
                        st.session_state["logged_in"] = True
                        st.rerun()
                    else:
                        st.error("❌ Username atau Password tidak sesuai!")

            with st.expander("ℹ️ Informasi Akun Demo (UAS)"):
                st.caption("Username: `admin`  |  Password: `admin123`")

    st.markdown(
        """
        <div class="app-footer">
            <b>Proyek Akhir / UAS Kecerdasan Buatan &copy; 2026</b><br>
            Adli Nabil Mubarok &bull; Bagas Habib Waliyudin &bull; Rhofy Gymnastiar Akbari
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# HALAMAN UTAMA (DASHBOARD)
# ==========================================
else:
    @st.cache_resource
    def load_detector():
        return APDDetector(model_path="best.pt", conf_threshold=0.25)

    detector = load_detector()
    db = DatabaseManager()
    current_log_count = len(get_violations_df())

    # --- SIDEBAR NAVIGASI & KONTROL ---
    with st.sidebar:
        st.markdown("<div class='gradient-text' style='font-size: 1.9rem;'>🛡️ SafeVision</div>", unsafe_allow_html=True)
        st.caption("K3 PPE Compliance Monitoring System")
        st.divider()

        menu = st.radio(
            "📌 Navigasi Utama",
            [
                "💻 Kamera Laptop",
                "📱 Kamera HP (IP Camera)",
                "📤 Upload Foto",
                "📊 Dashboard & Log",
            ],
        )

        st.divider()
        st.subheader("⚙️ Parameter Deteksi AI")
        new_conf = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Semakin tinggi nilai, semakin ketat AI dalam memvalidasi deteksi objek.",
        )
        detector.conf_threshold = new_conf

        cooldown_sec = st.slider(
            "Cooldown Simpan Bukti (Detik)",
            min_value=1,
            max_value=30,
            value=5,
            step=1,
            help="Jeda minimum antar penyimpanan foto bukti untuk jenis pelanggaran yang sama.",
        )

        st.divider()
        with st.container(border=True):
            st.caption("🟢 **Model:** YOLOv8n (`best.pt`)")
            st.caption("🗄️ **Database:** SQLite3 (`ppe_log.db`)")
            st.caption(f"🚨 **Tercatat:** `{current_log_count}` kasus pelanggaran")

        if st.button("🚪 Logout", width="stretch"):
            st.session_state["logged_in"] = False
            st.rerun()

    # --- FUNGSI REUSABLE UNTUK STREAMING KAMERA ---
    def start_camera_stream(cam_source, key_suffix: str):
        col1, col2 = st.columns([2.8, 1.2], gap="large")

        with col1:
            run_camera = st.toggle("🟢 Aktifkan Pemantauan Kamera Real-Time", key=f"cam_toggle_{key_suffix}")
            frame_window = st.empty()

            if not run_camera:
                frame_window.markdown(
                    """
                    <div class="camera-placeholder">
                        <h3>📷 Kamera dalam Mode Siaga (Standby)</h3>
                        <p>Aktifkan tombol <b>"Aktifkan Pemantauan Kamera Real-Time"</b> di atas untuk memulai deteksi APD.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col2:
            st.subheader("📡 Status Langsung")
            status_placeholder = st.empty()
            status_placeholder.info("⏳ Menunggu kamera diaktifkan...")

            m1, m2 = st.columns(2)
            fps_metric = m1.empty()
            saved_metric = m2.empty()
            fps_metric.metric("⚡ Kecepatan", "- FPS")
            saved_metric.metric("📸 Tersimpan Sesi Ini", "0")

            with st.expander("ℹ️ Panduan Warna & Sistem", expanded=True):
                st.markdown(
                    f"""
                    - 🟥 **Kotak Merah:** Pelanggaran (`no-helmet`, `no-vest`)
                    - 🟩 **Kotak Hijau:** Patuh APD (`helmet`, `vest`)
                    - ⏱️ **Cooldown Aktif:** `{cooldown_sec}` detik per jenis pelanggaran
                    - 🎯 **Threshold Saat Ini:** `{detector.conf_threshold:.2f}`
                    """
                )

        if run_camera:
            cap = cv2.VideoCapture(cam_source)
            last_log_time = {"no-helmet": 0.0, "no-vest": 0.0}
            session_saved = 0
            prev_time = time.time()

            while run_camera:
                ret, frame = cap.read()
                if not ret:
                    frame_window.error(
                        "❌ Gagal mengakses stream kamera. Periksa koneksi jaringan/URL atau pastikan kamera tidak sedang dipakai aplikasi lain."
                    )
                    status_placeholder.error("🔌 Koneksi Kamera Terputus")
                    break

                processed_frame, violations = detector.process_frame(frame.copy())

                now_time = time.time()
                fps = 1.0 / max(now_time - prev_time, 1e-6)
                prev_time = now_time

                newly_logged = False
                for violation in violations:
                    if (now_time - last_log_time.get(violation, 0.0)) > cooldown_sec:
                        db.log_violation(violation, processed_frame)
                        last_log_time[violation] = now_time
                        session_saved += 1
                        newly_logged = True

                fps_metric.metric("⚡ Kecepatan", f"{fps:.1f} FPS")
                saved_metric.metric("📸 Tersimpan Sesi Ini", f"{session_saved}")

                if newly_logged:
                    status_placeholder.warning(
                        f"📸 **BUKTI TERSIMPAN KE DATABASE!**\n\nPelanggaran: `{', '.join(violations)}`"
                    )
                elif violations:
                    status_placeholder.error(
                        f"⚠️ **PELANGGARAN TERDETEKSI**\n\nJenis: `{', '.join(violations)}`"
                    )
                else:
                    status_placeholder.success("✅ **AREA AMAN**\n\nSeluruh pekerja mematuhi standar APD.")

                frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                frame_window.image(frame_rgb, width="stretch")

            cap.release()

    # --- FUNGSI LIVE STREAM WEBRTC (JALAN DI HOSTING STREAMLIT CLOUD & LOKAL) ---
    def start_webrtc_stream(key_suffix: str):
        state_key = f"webrtc_monitor_{key_suffix}"
        if state_key not in st.session_state:
            st.session_state[state_key] = StreamMonitorState()

        monitor: StreamMonitorState = st.session_state[state_key]
        with monitor.lock:
            monitor.conf_threshold = new_conf
            monitor.cooldown_sec = cooldown_sec

        has_turn_env = any(
            os.getenv(k)
            for k in ("HF_TOKEN", "CLOUDFLARE_TURN_KEY_ID", "TWILIO_ACCOUNT_SID")
        )
        rtc_cfg = (
            None
            if has_turn_env
            else {
                "iceServers": [
                    {
                        "urls": [
                            "stun:stun.l.google.com:19302",
                            "stun:stun1.l.google.com:19302",
                            "stun:stun2.l.google.com:19302",
                            "stun:stun.cloudflare.com:3478",
                        ]
                    }
                ]
            }
        )

        def video_frame_callback(frame: "av.VideoFrame") -> "av.VideoFrame":
            img = frame.to_ndarray(format="bgr24")

            with monitor.lock:
                active_conf = monitor.conf_threshold
                active_cooldown = monitor.cooldown_sec

            with monitor.infer_lock:
                detector.conf_threshold = active_conf
                processed_frame, violations = detector.process_frame(img)

            now_time = time.time()
            with monitor.lock:
                if monitor.prev_time > 0:
                    inst_fps = 1.0 / max(now_time - monitor.prev_time, 1e-6)
                    monitor.fps = (
                        inst_fps
                        if monitor.fps == 0.0
                        else (0.7 * monitor.fps + 0.3 * inst_fps)
                    )
                monitor.prev_time = now_time
                monitor.current_violations = list(violations)

                to_log = []
                for violation in violations:
                    if (now_time - monitor.last_log_time.get(violation, 0.0)) > active_cooldown:
                        monitor.last_log_time[violation] = now_time
                        monitor.session_saved += 1
                        monitor.last_saved_at = now_time
                        to_log.append(violation)

            for violation in to_log:
                db.log_violation(violation, processed_frame)

            return av.VideoFrame.from_ndarray(processed_frame, format="bgr24")

        col1, col2 = st.columns([2.8, 1.2], gap="large")

        with col1:
            webrtc_ctx = webrtc_streamer(
                key=f"safevision_webrtc_{key_suffix}",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=rtc_cfg,
                media_stream_constraints={
                    "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                    "audio": False,
                },
                video_frame_callback=video_frame_callback,
                async_processing=True,
                video_html_attrs={
                    "autoPlay": True,
                    "controls": False,
                    "muted": True,
                    "playsInline": True,
                    "style": {
                        "width": "100%",
                        "borderRadius": "14px",
                        "border": "1px solid #2B344A",
                    },
                },
            )
            if not webrtc_ctx.state.playing:
                st.caption(
                    "💡 Klik tombol **START** di atas (dan pilih kamera lewat **SELECT DEVICE** bila perlu) untuk memulai *live stream* deteksi APD secara *real-time*."
                )

        with col2:
            st.subheader("📡 Status Langsung")

            @st.fragment(run_every=1.5 if webrtc_ctx.state.playing else None)
            def render_live_status():
                with monitor.lock:
                    cur_fps = monitor.fps
                    cur_saved = monitor.session_saved
                    cur_viols = list(monitor.current_violations)
                    recent_save = (time.time() - monitor.last_saved_at) <= 2.5

                if not webrtc_ctx.state.playing:
                    st.info("⏳ Klik **START** pada panel video untuk mengaktifkan kamera...")
                    disp_fps = "- FPS"
                else:
                    disp_fps = f"{cur_fps:.1f} FPS" if cur_fps > 0 else "... FPS"
                    if recent_save and cur_viols:
                        st.warning(
                            f"📸 **BUKTI TERSIMPAN KE DATABASE!**\n\nPelanggaran: `{', '.join(cur_viols)}`"
                        )
                    elif cur_viols:
                        st.error(
                            f"⚠️ **PELANGGARAN TERDETEKSI**\n\nJenis: `{', '.join(cur_viols)}`"
                        )
                    else:
                        st.success("✅ **AREA AMAN**\n\nSeluruh pekerja mematuhi standar APD.")

                m1, m2 = st.columns(2)
                m1.metric("⚡ Kecepatan", disp_fps)
                m2.metric("📸 Tersimpan Sesi Ini", f"{cur_saved}")

            render_live_status()

            with st.expander("ℹ️ Panduan Warna & Sistem", expanded=True):
                st.markdown(
                    f"""
                    - 🟥 **Kotak Merah:** Pelanggaran (`no-helmet`, `no-vest`)
                    - 🟩 **Kotak Hijau:** Patuh APD (`helmet`, `vest`)
                    - ⏱️ **Cooldown Aktif:** `{cooldown_sec}` detik per jenis pelanggaran
                    - 🎯 **Threshold Saat Ini:** `{detector.conf_threshold:.2f}`
                    """
                )

    # --- HALAMAN 1: KAMERA LAPTOP ---
    if menu == "💻 Kamera Laptop":
        render_page_banner(
            "💻 Pemantauan via Kamera Laptop",
            "Deteksi kepatuhan penggunaan helm dan rompi keselamatan secara real-time melalui live video stream.",
            [
                "Protokol: WebRTC Live Stream" if WEBRTC_AVAILABLE else "Sumber: Webcam Internal (Index 0)",
                f"Confidence: {detector.conf_threshold:.2f}",
                f"Cooldown: {cooldown_sec}s",
            ],
        )
        if WEBRTC_AVAILABLE:
            start_webrtc_stream("laptop")
        else:
            start_camera_stream(0, "laptop")

    # --- HALAMAN 2: KAMERA HP (IP CAMERA) ---
    elif menu == "📱 Kamera HP (IP Camera)":
        render_page_banner(
            "📱 Pemantauan via IP Camera (Nirkabel)",
            "Hubungkan kamera smartphone Android melalui jaringan Wi-Fi lokal menggunakan aplikasi IP Webcam.",
            [
                "Protokol: HTTP MJPEG Stream",
                f"Confidence: {detector.conf_threshold:.2f}",
                f"Cooldown: {cooldown_sec}s",
            ],
        )

        with st.container(border=True):
            col_url, col_tip = st.columns([2.2, 1.2], gap="medium")
            with col_url:
                ip_url = st.text_input(
                    "🔗 Tautan Stream Video (URL):",
                    value="http://192.168.1.3:8080/video",
                    placeholder="Contoh: http://192.168.1.10:8080/video",
                )
            with col_tip:
                st.caption("💡 **Tips Koneksi:**")
                st.caption("Pastikan laptop & HP berada di Wi-Fi yang sama dan akhiri URL dengan `/video`.")

        start_camera_stream(ip_url, "hp")

    # --- HALAMAN 3: UPLOAD FOTO ---
    elif menu == "📤 Upload Foto":
        render_page_banner(
            "📤 Inspeksi Kepatuhan APD via Foto",
            "Unggah foto dokumentasi lapangan untuk melakukan audit kepatuhan K3 beserta rincian tingkat keyakinan (confidence) AI.",
            [
                "Format: JPG / JPEG / PNG",
                f"Confidence: {detector.conf_threshold:.2f}",
                "Mode: Audit Statis",
            ],
        )

        uploaded_file = st.file_uploader(
            "Pilih foto area kerja untuk dianalisis",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if frame is None:
                st.error("❌ File gambar tidak dapat dibaca. Silakan unggah file gambar lain.")
            else:
                processed_frame, violations, detections = analyze_static_image(detector, frame)
                frame_orig_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_res_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

                counts = Counter(d["Kelas Objek"] for d in detections)
                compliant_count = counts.get("helmet", 0) + counts.get("vest", 0)
                violation_count = counts.get("no-helmet", 0) + counts.get("no-vest", 0)

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("🔍 Total Objek Terdeteksi", f"{len(detections)}")
                k2.metric("✅ Atribut Patuh (Helm/Rompi)", f"{compliant_count}")
                k3.metric("🚨 Atribut Pelanggaran", f"{violation_count}")
                k4.metric("👷 Pekerja Terdeteksi", f"{counts.get('person', 0)}")

                st.write("")
                col_img, col_res = st.columns([1.85, 1.15], gap="large")

                with col_img:
                    tab_ai, tab_orig = st.tabs(["🎯 Hasil Deteksi AI", "🖼️ Foto Asli"])
                    with tab_ai:
                        st.image(frame_res_rgb, caption="Visualisasi Bounding Box YOLOv8", width="stretch")
                    with tab_orig:
                        st.image(frame_orig_rgb, caption=f"Foto Asli: {uploaded_file.name}", width="stretch")

                with col_res:
                    with st.container(border=True):
                        st.subheader("📋 Kesimpulan Audit")
                        if violations:
                            formatted_v = "\n".join(
                                f"- **{VIOLATION_LABELS.get(v, v)}**" for v in violations
                            )
                            st.error(f"⚠️ **Terdeteksi Pelanggaran K3:**\n\n{formatted_v}")
                        elif len(detections) == 0:
                            st.warning(
                                "🔎 **Tidak Ada Objek Terdeteksi**\n\nCoba turunkan nilai *Confidence Threshold* di sidebar jika objek terlihat kecil/jauh."
                            )
                        else:
                            st.success(
                                "✅ **Kepatuhan Terpenuhi**\n\nTidak ditemukan pelanggaran `no-helmet` maupun `no-vest` pada gambar."
                            )

                        if detections:
                            st.markdown("**Rincian Deteksi Objek:**")
                            det_df = pd.DataFrame(detections)
                            st.dataframe(
                                det_df,
                                hide_index=True,
                                width="stretch",
                                height=min(220, 42 + len(det_df) * 36),
                                column_config={
                                    "Confidence": st.column_config.ProgressColumn(
                                        "Confidence (%)",
                                        format="%.1f%%",
                                        min_value=0,
                                        max_value=100,
                                    )
                                },
                            )

                        st.divider()
                        ok_buf, encoded_img = cv2.imencode(".jpg", processed_frame)
                        if ok_buf:
                            st.download_button(
                                label="📥 Unduh Gambar Hasil Deteksi",
                                data=encoded_img.tobytes(),
                                file_name=f"hasil_audit_{os.path.splitext(uploaded_file.name)[0]}.jpg",
                                mime="image/jpeg",
                                width="stretch",
                            )

                        if violations:
                            if st.button("💾 Simpan Bukti ke Database", type="primary", width="stretch"):
                                for v in violations:
                                    db.log_violation(v, processed_frame)
                                st.toast("Bukti pelanggaran berhasil disimpan ke database!", icon="✅")
                                st.success("✅ Bukti berhasil tercatat di Dashboard & Log!")

    # --- HALAMAN 4: DASHBOARD & LOG ---
    elif menu == "📊 Dashboard & Log":
        render_page_banner(
            "📊 Analitik & Log Pelanggaran K3",
            "Rekapitulasi data historis pelanggaran APD yang terekam oleh sistem lengkap dengan grafik analitik dan galeri bukti visual.",
            ["Database: SQLite3", "Ekspor: CSV Report", "Bukti Visual: Folder evidence/"],
        )

        df = get_violations_df("ppe_log.db")

        if df.empty:
            with st.container(border=True):
                st.info(
                    "🎉 **Belum Ada Pelanggaran Tercatat!**\n\n"
                    "Database saat ini masih kosong. Silakan lakukan pengujian melalui menu **📤 Upload Foto** "
                    "atau **💻 Kamera Laptop** untuk melihat grafik analitik dan galeri bukti di halaman ini."
                )
        else:
            df["parsed_time"] = pd.to_datetime(df["timestamp"], errors="coerce")

            total_cases = len(df)
            no_helmet_cases = int((df["violation_type"] == "no-helmet").sum())
            no_vest_cases = int((df["violation_type"] == "no-vest").sum())
            latest_ts = df["timestamp"].iloc[0]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("🚨 Total Pelanggaran", f"{total_cases} Kasus")
            c2.metric("🪖 Tanpa Helm (no-helmet)", f"{no_helmet_cases} Kasus")
            c3.metric("🦺 Tanpa Rompi (no-vest)", f"{no_vest_cases} Kasus")
            c4.metric("🕒 Kejadian Terakhir", latest_ts.split(" ")[-1], help=f"Tanggal & Waktu: {latest_ts}")

            st.write("")

            # --- BARIS FILTER & AKSI ---
            with st.container(border=True):
                f_col1, f_col2, f_col3, f_col4 = st.columns([1.4, 1.2, 1, 1], gap="medium")
                with f_col1:
                    selected_types = st.multiselect(
                        "🔎 Filter Jenis Pelanggaran",
                        options=["no-helmet", "no-vest"],
                        default=["no-helmet", "no-vest"],
                        format_func=lambda x: VIOLATION_LABELS.get(x, x),
                    )
                with f_col2:
                    gallery_limit = st.selectbox(
                        "🖼️ Tampilan Galeri Bukti",
                        options=[8, 12, 24, 50],
                        index=1,
                        format_func=lambda x: f"Maksimal {x} Foto Terbaru",
                    )

                filtered_df = df[df["violation_type"].isin(selected_types)].copy()
                export_cols = ["id", "timestamp", "violation_type", "image_path"]
                csv_bytes = filtered_df[export_cols].to_csv(index=False).encode("utf-8")

                with f_col3:
                    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                    st.download_button(
                        label="📥 Unduh CSV",
                        data=csv_bytes,
                        file_name="laporan_k3_safevision.csv",
                        mime="text/csv",
                        type="primary",
                        width="stretch",
                    )
                with f_col4:
                    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                    with st.popover("🗑️ Reset Data", width="stretch"):
                        st.warning(
                            "⚠️ Tindakan ini akan menghapus **seluruh riwayat pelanggaran** di database dan semua foto di folder `evidence/`."
                        )
                        if st.button("Ya, Hapus Semua Data", type="primary", width="stretch"):
                            conn = sqlite3.connect("ppe_log.db")
                            cursor = conn.cursor()
                            cursor.execute("DELETE FROM violations")
                            conn.commit()
                            conn.close()
                            if os.path.exists("evidence"):
                                for file in os.listdir("evidence"):
                                    if file.lower().endswith((".jpg", ".jpeg", ".png")):
                                        os.remove(os.path.join("evidence", file))
                            st.toast("Database & folder evidence berhasil dibersihkan!", icon="🗑️")
                            time.sleep(0.6)
                            st.rerun()

            st.write("")

            # --- GRAFIK & TABEL RIWAYAT ---
            col_chart, col_table = st.columns([1.1, 1.4], gap="large")

            with col_chart:
                with st.container(border=True):
                    tab_dist, tab_trend = st.tabs(["📊 Distribusi Jenis", "📈 Tren Waktu"])
                    with tab_dist:
                        if filtered_df.empty:
                            st.caption("Tidak ada data sesuai filter.")
                        else:
                            dist_series = filtered_df["violation_type"].value_counts()
                            st.bar_chart(dist_series, color="#FF4B4B", height=260)
                    with tab_trend:
                        valid_time_df = filtered_df.dropna(subset=["parsed_time"]).copy()
                        if valid_time_df.empty:
                            st.caption("Data waktu belum cukup untuk menampilkan tren.")
                        else:
                            valid_time_df["Periode"] = valid_time_df["parsed_time"].dt.strftime("%Y-%m-%d %H:00")
                            trend_series = valid_time_df.groupby("Periode").size()
                            st.area_chart(trend_series, color="#00C6FF", height=260)

            with col_table:
                with st.container(border=True):
                    st.subheader("🗂️ Tabel Riwayat Pelanggaran")
                    display_df = filtered_df[["id", "timestamp", "violation_type", "image_path"]].copy()
                    display_df["violation_label"] = display_df["violation_type"].map(
                        lambda x: VIOLATION_LABELS.get(x, x)
                    )
                    display_df["file_name"] = display_df["image_path"].map(lambda p: os.path.basename(str(p)))

                    st.dataframe(
                        display_df[["id", "timestamp", "violation_label", "file_name"]],
                        hide_index=True,
                        width="stretch",
                        height=280,
                        column_config={
                            "id": st.column_config.NumberColumn("ID", width="small"),
                            "timestamp": st.column_config.TextColumn("Waktu Kejadian"),
                            "violation_label": st.column_config.TextColumn("Jenis Pelanggaran"),
                            "file_name": st.column_config.TextColumn("File Bukti"),
                        },
                    )

            st.divider()
            st.subheader("📸 Galeri Bukti Pelanggaran")

            gallery_df = filtered_df.head(gallery_limit).reset_index(drop=True)
            if gallery_df.empty:
                st.caption("Tidak ada bukti foto untuk filter yang dipilih.")
            else:
                cols = st.columns(4, gap="medium")
                for idx, row in gallery_df.iterrows():
                    with cols[idx % 4]:
                        with st.container(border=True):
                            img_path = row["image_path"]
                            if os.path.exists(img_path):
                                st.image(img_path, width="stretch")
                            else:
                                st.caption("⚠️ File gambar tidak ditemukan")

                            tag_class = (
                                "violation-tag-helmet"
                                if row["violation_type"] == "no-helmet"
                                else "violation-tag-vest"
                            )
                            tag_text = VIOLATION_LABELS.get(row["violation_type"], row["violation_type"])
                            st.markdown(
                                f"<span class='{tag_class}'>{tag_text}</span>",
                                unsafe_allow_html=True,
                            )
                            st.caption(f"🕒 {row['timestamp']}  •  ID #{row['id']}")
