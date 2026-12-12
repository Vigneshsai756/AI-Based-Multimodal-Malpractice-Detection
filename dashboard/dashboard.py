import streamlit as st
import pandas as pd
import os
import sys
from pathlib import Path
import plotly.express as px
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

# Ensure workspace root is in sys.path so config is always loaded cleanly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config

# -------------------------------------------------------------
# Page Configuration & Application Theme
# -------------------------------------------------------------
st.set_page_config(
    page_title="AI Multi-Student Proctoring System - Enterprise Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Auto-refresh every 3 seconds for live proctoring telemetry
st_autorefresh(interval=3000, key="proctoring_live_refresh")

# Helper function for streamlit container width to handle version compatibility cleanly
def get_container_width():
    return True

# -------------------------------------------------------------
# Enterprise Dark Glassmorphism CSS Styling
# -------------------------------------------------------------
st.markdown("""
<style>
    /* Main Background & Typography */
    .stApp {
        background: linear-gradient(135deg, #0B0F19 0%, #111827 50%, #1E293B 100%);
        color: #F8FAFC;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Header Card */
    .main-header {
        background: rgba(17, 24, 39, 0.85);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 18px;
        padding: 24px 30px;
        margin-bottom: 24px;
        box-shadow: 0 10px 40px 0 rgba(0, 0, 0, 0.45);
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    .header-title-box h1 {
        color: #38BDF8;
        font-weight: 800;
        margin: 0;
        font-size: 2.3rem;
        letter-spacing: -0.5px;
    }

    .header-subtext {
        color: #94A3B8;
        margin-top: 6px;
        font-size: 0.95rem;
    }

    .live-indicator {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(239, 68, 68, 0.15);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
        padding: 6px 14px;
        border-radius: 30px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.8px;
    }

    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #EF4444;
        border-radius: 50%;
        box-shadow: 0 0 10px #EF4444;
    }

    /* Metric Cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(56, 189, 248, 0.4);
    }

    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 6px;
    }

    .metric-label {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #94A3B8;
        font-weight: 600;
    }

    /* Student Status Panel Cards */
    .student-card {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
    }

    .status-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }

    .badge-low { background: rgba(34, 197, 94, 0.18); color: #4ADE80; border: 1px solid #22C55E; }
    .badge-medium { background: rgba(234, 179, 8, 0.18); color: #FACC15; border: 1px solid #EAB308; }
    .badge-high { background: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid #EF4444; }

    .telemetry-row {
        display: flex;
        justify-content: space-between;
        padding: 8px 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        font-size: 0.92rem;
    }
    
    .telemetry-label { color: #94A3B8; }
    .telemetry-val { color: #F1F5F9; font-weight: 600; }

    /* Score Progress Bar Container */
    .integrity-bar-bg {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        height: 8px;
        width: 100%;
        margin-top: 10px;
        overflow: hidden;
    }
    
    .integrity-bar-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 0.4s ease;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Data Loader & Normalizer
# -------------------------------------------------------------
CSV_FILE = str(config.CSV_FILE)
EVIDENCE_DIR = str(config.EVIDENCE_DIR)


@st.cache_data(ttl=2)
def load_data():
    """
    Loads violation records from database/violations.csv safely.
    Handles 8-column schemas (Video_Time, Source) and legacy formats automatically.
    """
    cols_8 = ["Timestamp", "Video_Time", "Source", "Student ID", "Violation", "Risk", "Score", "Evidence Path"]
    if not os.path.exists(CSV_FILE):
        return pd.DataFrame(columns=cols_8)

    try:
        df = pd.read_csv(CSV_FILE, on_bad_lines="skip")
        
        for col in cols_8:
            if col not in df.columns:
                if col == "Student ID":
                    df["Student ID"] = "Student 1"
                elif col == "Video_Time":
                    df["Video_Time"] = "N/A"
                elif col == "Source":
                    df["Source"] = "webcam"
                elif col == "Evidence Path" and "Evidence" in df.columns:
                    df["Evidence Path"] = df["Evidence"]
                else:
                    df[col] = "N/A"

        df["Student ID"] = df["Student ID"].fillna("Student 1").astype(str)
        df["Video_Time"] = df["Video_Time"].fillna("N/A").astype(str)
        df["Source"] = df["Source"].fillna("webcam").astype(str)
        df["Risk"] = df["Risk"].fillna("LOW").astype(str)
        df["Score"] = pd.to_numeric(df["Score"], errors="coerce").fillna(0).astype(int)
        df["Violation"] = df["Violation"].fillna("Unknown").astype(str)
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S").fillna("Unknown")

        return df
    except Exception as e:
        st.error(f"Error loading CSV dataset: {e}")
        return pd.DataFrame(columns=cols_8)


df = load_data()

# -------------------------------------------------------------
# Sidebar Navigation & Proctor Controls
# -------------------------------------------------------------
st.sidebar.markdown("## 🛡️ Proctor Controls")

# Video Upload Box (Phase 3 Requirement)
st.sidebar.markdown("### 📤 Upload Exam Video")
uploaded_video = st.sidebar.file_uploader("Upload video file (.mp4)", type=["mp4"])
if uploaded_video is not None:
    dest_video_path = config.VIDEOS_DIR / uploaded_video.name
    with open(dest_video_path, "wb") as f:
        f.write(uploaded_video.getbuffer())
    st.sidebar.success(f"Saved to videos/{uploaded_video.name}")
    st.sidebar.code(f"python app.py --video videos/{uploaded_video.name}")

# Source & Student Filters
source_list = ["All Sources"] + sorted(list(df["Source"].unique())) if len(df) else ["All Sources"]
selected_source = st.sidebar.selectbox("Filter Video/Webcam Source", source_list)

student_list = ["All Students"] + sorted(list(df["Student ID"].unique())) if len(df) else ["All Students"]
selected_student = st.sidebar.selectbox("Filter Student", student_list)

risk_list = ["All Risks", "HIGH", "MEDIUM", "LOW"]
selected_risk = st.sidebar.selectbox("Filter Risk Level", risk_list)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Threshold Settings")
st.sidebar.info(f"Persistence Window: {config.persistence_seconds}s\nPhone Threshold: {config.PHONE_CONF_THRESHOLD}")


# Apply Filter Criteria
filtered_df = df.copy()
if selected_student != "All Students":
    filtered_df = filtered_df[filtered_df["Student ID"] == selected_student]
if selected_risk != "All Risks":
    filtered_df = filtered_df[filtered_df["Risk"] == selected_risk]

# -------------------------------------------------------------
# Dashboard Banner Header
# -------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <div class="header-title-box">
        <h1>🛡️ AI Multi-Student Proctoring Command Center</h1>
        <div class="header-subtext">
            Enterprise real-time multi-candidate behavioral proctoring, collaboration tracking, and audit analysis.
        </div>
    </div>
    <div class="live-indicator">
        <div class="pulse-dot"></div>
        LIVE SESSION ACTIVE
    </div>
</div>
""", unsafe_allow_html=True)

# Live High-Risk Alert Banner
high_risk_incidents = df[df["Risk"] == "HIGH"] if len(df) else pd.DataFrame()
if len(high_risk_incidents):
    latest_high = high_risk_incidents.iloc[-1]
    st.error(f"⚠️ **HIGH RISK ALERT**: [{latest_high['Student ID']}] Violation: '{latest_high['Violation']}' logged at {latest_high['Timestamp']}.")

# -------------------------------------------------------------
# Top Analytics Metrics (Requirement 8)
# -------------------------------------------------------------
student_rows = df[df["Student ID"].str.contains("Student", case=False, na=False)] if len(df) else pd.DataFrame()
total_students_cnt = len(student_rows["Student ID"].unique()) if len(student_rows) else (1 if len(df) else 0)
total_violations_cnt = len(df)
collaboration_events_cnt = len(df[df["Violation"].str.contains("Collaboration", case=False, na=False)]) if len(df) else 0
high_risk_students_cnt = len(df[(df["Risk"] == "HIGH") & (df["Student ID"].str.contains("Student", case=False, na=False))]["Student ID"].unique()) if len(df) else 0
evidence_files_cnt = len([f for f in os.listdir(EVIDENCE_DIR) if f.endswith((".jpg", ".png", ".jpeg"))]) if os.path.exists(EVIDENCE_DIR) else 0

m1, m2, m3, m4, m5 = st.columns(5)

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Candidates</div>
        <div class="metric-value" style="color: #38BDF8;">{total_students_cnt}</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Violations</div>
        <div class="metric-value" style="color: #F87171;">{total_violations_cnt}</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Collaboration Events</div>
        <div class="metric-value" style="color: #FACC15;">{collaboration_events_cnt}</div>
    </div>
    """, unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">High Risk Candidates</div>
        <div class="metric-value" style="color: #EF4444;">{high_risk_students_cnt}</div>
    </div>
    """, unsafe_allow_html=True)

with m5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Evidence Captured</div>
        <div class="metric-value" style="color: #A78BFA;">{evidence_files_cnt}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# -------------------------------------------------------------
# Student Status Telemetry Panels (Requirement 7)
# -------------------------------------------------------------
st.markdown("### 🖥️ Real-time Student Telemetry Panels")

detected_students = sorted(list(df[df["Student ID"].str.contains("Student", case=False, na=False)]["Student ID"].unique())) if len(df) else ["Student 1"]

if detected_students:
    p_cols = st.columns(min(len(detected_students), 4))

    for idx, sid in enumerate(detected_students):
        col = p_cols[idx % 4]
        s_df = df[df["Student ID"] == sid]

        if len(s_df):
            latest = s_df.iloc[-1]
            s_risk = latest.get("Risk", "LOW")
            s_score = latest.get("Score", 0)
            latest_v = latest.get("Violation", "None")

            eye_val = "LOOKING AWAY" if "Looking Away" in latest_v else "CENTER"
            head_val = "HEAD TURNED" if "Head Turned" in latest_v else "CENTER"
            talking_val = "True" if "Talking" in latest_v else "False"
        else:
            s_risk = "LOW"
            s_score = 0
            eye_val = "CENTER"
            head_val = "CENTER"
            talking_val = "False"

        # Calculate Integrity Score % (100% - penalty points)
        integrity_score = max(0, 100 - (s_score * 5))
        bar_color = "#22C55E" if s_risk == "LOW" else ("#EAB308" if s_risk == "MEDIUM" else "#EF4444")
        badge_class = f"badge-{s_risk.lower()}"

        with col:
            st.markdown(f"""
            <div class="student-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                    <span style="font-weight: 700; font-size: 1.15rem; color: #F8FAFC;">{sid}</span>
                    <span class="status-badge {badge_class}">{s_risk} RISK</span>
                </div>
                <div class="telemetry-row">
                    <span class="telemetry-label">Eye Direction</span>
                    <span class="telemetry-val">{eye_val}</span>
                </div>
                <div class="telemetry-row">
                    <span class="telemetry-label">Head Direction</span>
                    <span class="telemetry-val">{head_val}</span>
                </div>
                <div class="telemetry-row">
                    <span class="telemetry-label">Talking</span>
                    <span class="telemetry-val">{talking_val}</span>
                </div>
                <div class="telemetry-row">
                    <span class="telemetry-label">Malpractice Points</span>
                    <span class="telemetry-val" style="color: #38BDF8;">{s_score} pts</span>
                </div>
                <div style="margin-top: 10px;">
                    <div style="display: flex; justify-content: space-between; font-size: 0.8rem; color: #94A3B8;">
                        <span>Integrity Index</span>
                        <span style="color: {bar_color}; font-weight: 700;">{integrity_score}%</span>
                    </div>
                    <div class="integrity-bar-bg">
                        <div class="integrity-bar-fill" style="width: {integrity_score}%; background: {bar_color};"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
else:
    st.info("No active student telemetries recorded yet.")

st.markdown("<br>", unsafe_allow_html=True)

# -------------------------------------------------------------
# Main Application Tabs
# -------------------------------------------------------------
t1, t2, t3, t4, t5, t6 = st.tabs([
    "📋 Violation Audit Log",
    "🎥 Video Analysis Summary",
    "📊 Integrity Analytics",
    "📑 Report Generator & Export",
    "📸 Evidence Vault",
    "⚙️ Proctor Rules Engine"
])

# Tab 1: Violation Log
with t1:
    st.markdown("#### Real-time Incident Audit Log")
    if len(filtered_df):
        display_cols = [c for c in ["Timestamp", "Video_Time", "Source", "Student ID", "Violation", "Risk", "Score", "Evidence Path"] if c in filtered_df.columns]
        st.dataframe(
            filtered_df[display_cols],
            use_container_width=get_container_width(),
            height=340
        )

        
        # CSV Download Button
        csv_data = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Violation Audit Log (CSV)",
            data=csv_data,
            file_name=f"proctoring_audit_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.info("No violation records found matching the active filter criteria.")

# Tab 2: Video Analysis Summary (Phase 3 Requirement)
with t2:
    st.markdown("#### 🎥 Video Analysis Summary & Forensic Replay")
    outputs_dir = str(config.OUTPUTS_DIR)
    summary_files = sorted([f for f in os.listdir(outputs_dir) if f.endswith("_summary.csv")]) if os.path.exists(outputs_dir) else []

    if summary_files:
        selected_summary = st.selectbox("Select Analyzed Video Clip", summary_files)
        s_path = os.path.join(outputs_dir, selected_summary)
        try:
            s_df = pd.read_csv(s_path)
            clip_base = selected_summary.replace("_summary.csv", "")

            c_v1, c_v2 = st.columns([3, 2])
            with c_v1:
                st.markdown(f"##### Confirmed Incident Breakdown: `{clip_base}`")
                if len(s_df):
                    st.dataframe(s_df, use_container_width=get_container_width())

                    # Metrics
                    s_m1, s_m2, s_m3 = st.columns(3)
                    with s_m1:
                        st.metric("Total Events", len(s_df))
                    with s_m2:
                        high_cnt = len(s_df[s_df["Risk"] == "HIGH"]) if "Risk" in s_df.columns else 0
                        st.metric("High Risk", high_cnt)
                    with s_m3:
                        stud_cnt = len(s_df["Student ID"].unique()) if "Student ID" in s_df.columns else 0
                        st.metric("Candidates Flagged", stud_cnt)
                else:
                    st.success("✅ Clean Session: No malpractice events confirmed during this video.")

            with c_v2:
                st.markdown("##### Annotated Video Playback")
                ann_video = os.path.join(outputs_dir, f"{clip_base}_annotated.mp4")
                if os.path.exists(ann_video):
                    st.video(ann_video)
                else:
                    st.info(f"Annotated video output will appear here once analysis runs: outputs/{clip_base}_annotated.mp4")

        except Exception as e:
            st.error(f"Error loading summary file: {e}")
    else:
        st.info("No video analysis summaries generated yet. Run 'python app.py --video videos/<clip>.mp4' to generate video reports.")

# Tab 3: Analytics & Charts
with t3:
    if len(df):
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("#### Malpractice Risk Level Distribution")
            risk_counts = df["Risk"].value_counts().reset_index()
            risk_counts.columns = ["Risk Level", "Incidents"]
            fig_risk = px.pie(
                risk_counts,
                values="Incidents",
                names="Risk Level",
                color="Risk Level",
                color_discrete_map={"LOW": "#22C55E", "MEDIUM": "#EAB308", "HIGH": "#EF4444"},
                hole=0.5
            )
            fig_risk.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#F8FAFC")
            st.plotly_chart(fig_risk, use_container_width=get_container_width())

        with c2:
            st.markdown("#### Incident Types Breakdown")
            v_counts = df["Violation"].value_counts().reset_index()
            v_counts.columns = ["Violation Type", "Incidents"]
            fig_v = px.bar(
                v_counts,
                x="Incidents",
                y="Violation Type",
                orientation="h",
                color="Incidents",
                color_continuous_scale="Viridis"
            )
            fig_v.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#F8FAFC")
            st.plotly_chart(fig_v, use_container_width=get_container_width())

        st.markdown("#### Incident Timeline Analysis")
        fig_time = px.scatter(
            df,
            x="Timestamp",
            y="Score",
            color="Risk",
            size="Score",
            hover_data=["Student ID", "Violation"],
            color_discrete_map={"LOW": "#22C55E", "MEDIUM": "#EAB308", "HIGH": "#EF4444"},
            title="Violation Severity Over Time"
        )
        fig_time.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#F8FAFC")
        st.plotly_chart(fig_time, use_container_width=get_container_width())

    else:
        st.info("No proctoring analytical data available yet.")

# Tab 4: Official Exam Integrity Report Generator
with t4:
    st.markdown("#### 📑 Formal Proctoring Audit Report Generator")
    st.write("Generate an official exam integrity audit report for institutional submission.")
    
    rep_student = st.selectbox("Select Candidate for Individual Audit", ["All Candidates Summary"] + detected_students)
    
    if st.button("📄 Generate Exam Integrity Audit Report"):
        rep_df = df if rep_student == "All Candidates Summary" else df[df["Student ID"] == rep_student]
        
        report_text = f"""====================================================
AI MULTI-STUDENT PROCTORING SYSTEM - AUDIT REPORT
Generated On: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Target Candidate: {rep_student}
====================================================

SUMMARY METRICS:
- Total Logged Incidents: {len(rep_df)}
- High Risk Violations: {len(rep_df[rep_df['Risk'] == 'HIGH'])}
- Medium Risk Violations: {len(rep_df[rep_df['Risk'] == 'MEDIUM'])}
- Low Risk Violations: {len(rep_df[rep_df['Risk'] == 'LOW'])}

INCIDENT SUMMARY DETAILS:
"""
        for _, r in rep_df.iterrows():
            report_text += f"[{r['Timestamp']}] [{r['Student ID']}] Violation: '{r['Violation']}' | Risk: {r['Risk']} | Score: {r['Score']}\n"

        report_text += "\n====================================================\nPROCTORING STATUS: COMPLETED\n"
        
        st.text_area("Official Report Output", report_text, height=280)
        
        st.download_button(
            label="💾 Download Official Audit Report (.txt)",
            data=report_text,
            file_name=f"audit_report_{rep_student.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain"
        )

# Tab 5: Evidence Vault
with t5:
    st.markdown("#### 📸 Captured Forensic Evidence Images")
    if os.path.exists(EVIDENCE_DIR):
        img_list = [f for f in os.listdir(EVIDENCE_DIR) if f.endswith((".jpg", ".png", ".jpeg"))]

        if selected_student != "All Students":
            s_clean = selected_student.lower().replace(" ", "")
            img_list = [f for f in img_list if s_clean in f.lower() or ("collaboration" in f.lower() and "collaboration" in selected_student.lower())]

        if img_list:
            ev_cols = st.columns(4)
            for i, img_name in enumerate(img_list[::-1]):  # Show newest first
                img_path = os.path.join(EVIDENCE_DIR, img_name)
                ev_cols[i % 4].image(
                    img_path,
                    caption=img_name,
                    use_container_width=get_container_width()
                )
        else:
            st.info("No forensic evidence captured for selected filter criteria.")
    else:
        st.warning("Evidence vault folder missing.")

# Tab 6: Rule Engine Configurator
with t6:
    st.markdown("#### ⚙️ Proctoring Rule Engine Matrix")
    st.write("Configured point weights and confirmation threshold rules enforced by the AI proctor engine.")
    
    timer_str = f"{config.CONFIRM_TIME} seconds"
    rules_data = [
        {"Violation": "Phone In Hand", "Points": config.POINT_PHONE_IN_HAND, "Confirmation Timer": timer_str, "Category": "Severe"},
        {"Violation": "Phone Detected", "Points": config.POINT_PHONE_DETECTED, "Confirmation Timer": timer_str, "Category": "Severe"},
        {"Violation": "Possible Phone Call", "Points": getattr(config, "POINT_POSSIBLE_PHONE_CALL", 8), "Confirmation Timer": timer_str, "Category": "Severe Hand-to-Ear"},
        {"Violation": "Candidate Left / Face Not Visible", "Points": getattr(config, "POINT_FACE_NOT_VISIBLE", 5), "Confirmation Timer": f"{getattr(config, 'FACE_NOT_VISIBLE_SECONDS', 3)}s", "Category": "Absence"},
        {"Violation": "Face Covered", "Points": config.POINT_FACE_COVERED, "Confirmation Timer": timer_str, "Category": "Moderate"},
        {"Violation": "Talking", "Points": config.POINT_TALKING, "Confirmation Timer": timer_str, "Category": "Moderate"},
        {"Violation": "Eyes Away From Book", "Points": getattr(config, "POINT_EYES_AWAY_FROM_BOOK", 3), "Confirmation Timer": timer_str, "Category": "Minor"},
        {"Violation": "Looking Away", "Points": config.POINT_LOOKING_AWAY, "Confirmation Timer": timer_str, "Category": "Minor"},
        {"Violation": "Head Turned", "Points": config.POINT_HEAD_TURNED, "Confirmation Timer": timer_str, "Category": "Minor"},
        {"Violation": "Possible Collaboration", "Points": config.POINT_COLLABORATION, "Confirmation Timer": timer_str, "Category": "Critical Cross-Student"}
    ]
    st.table(pd.DataFrame(rules_data))