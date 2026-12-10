import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "venv311/lib/python3.11/site-packages"))

import cv2
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from utils.video_utils import GuardEyeAnalyzer, get_video_metadata

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="GuardEye — Threat Detection",
    page_icon="🛡️",
    layout="wide",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 2rem; font-weight: 700; }
.risk-high   { color: #e74c3c; font-weight: bold; }
.risk-medium { color: #e67e22; font-weight: bold; }
.risk-low    { color: #f1c40f; font-weight: bold; }
.risk-safe   { color: #2ecc71; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("# 🛡️ GuardEye")
st.caption("Multi-modal threat detection · Risk scoring · Real-time video analysis")
st.divider()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.shields.io/badge/GuardEye-v2.0-blue", width=130)
    st.header("⚙️ Settings")

    st.subheader("📁 Video Source")
    input_mode = st.radio("Source", ["Upload Video", "Select Sample"], horizontal=True)

    # ── Demo videoları (en üstte sabit) ────────────────────────────────────────
    DEMO_VIDEOS = {
        "✅ Normal — normal_demo":      ROOT / "data/videos/normal_demo.mp4",
        "🔴 Aggressive — V_1":         ROOT / "data/videos/V_1.mp4",
        "🟡 Suspicious — Burglary002": ROOT / "data/videos/Burglary002_x264.mp4",
    }
    demo_available = {k: v for k, v in DEMO_VIDEOS.items() if v.exists()}
    if demo_available:
        st.markdown("**🎯 Demo Videos**")
        demo_choice = st.radio("", ["— none —"] + list(demo_available.keys()), label_visibility="collapsed")
    else:
        demo_choice = "— none —"

    st.divider()

    video_path = None
    if demo_choice != "— none —":
        video_path = str(demo_available[demo_choice])
    elif input_mode == "Upload Video":
        ufile = st.file_uploader("Choose a video file", type=["mp4", "mov", "avi", "mkv"])
        if ufile:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(ufile.name).suffix or ".mp4")
            tmp.write(ufile.getbuffer()); tmp.close()
            video_path = tmp.name
    else:
        exts = {".mp4", ".mov", ".avi", ".mkv"}
        candidates = []
        for folder in ["3class/aggressive", "3class/normal", "3class/suspicious", "."]:
            p = ROOT / "data" / "videos" / folder
            if p.exists():
                candidates += [f for f in sorted(p.iterdir()) if f.suffix.lower() in exts]
        if candidates:
            sel = st.selectbox("Select video", candidates,
                               format_func=lambda p: f"{p.parent.name}/{p.name}")
            video_path = str(sel)
        else:
            st.info("No videos found in data/videos/")

    st.subheader("🎛️ Analysis Parameters")
    frame_stride   = st.slider("Analyze every N-th frame", 1, 10, 3)
    max_frames     = st.slider("Maximum frames", 30, 600, 180, step=30)
    operating_mode = st.selectbox("Risk mode",
                                  ["balanced", "high_recall", "low_false_alarm"],
                                  format_func={"balanced":        "⚖️ Balanced",
                                               "high_recall":     "🔍 High Recall",
                                               "low_false_alarm": "🎯 Low False Alarm"}.get)

    st.subheader("🏢 Environment Profile")
    environment = st.selectbox("Environment",
                                ["general", "school", "hospital", "gym", "mall"],
                                format_func={"general":  "🌐 General",
                                             "school":   "🏫 School",
                                             "hospital": "🏥 Hospital",
                                             "gym":      "🏋️ Gym",
                                             "mall":     "🛒 Shopping Mall"}.get)

    st.divider()
    run_btn = st.button("▶️ Run Analysis", type="primary",
                        disabled=video_path is None, use_container_width=True)

# ── Landing Page ───────────────────────────────────────────────────────────────
if not video_path:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🔬 Modules", "7",
              help="YOLO Object, MediaPipe Pose, Action SVM+RF, FER Emotion, Proximity, Risk Scorer, Alert")
    c2.metric("🎯 Classes", "3",
              help="Normal / Aggressive / Suspicious")
    c3.metric("📊 Full Eval Accuracy", "72.4%",
              help="468-video full dataset evaluation (156 per class)")
    c4.metric("⚡ AUC-ROC", "0.857",
              help="Macro OvR AUC-ROC across 3 classes (normal / aggressive / suspicious)")
    st.divider()

    tab1, tab2, tab3 = st.tabs(["📋 System Overview", "📈 Evaluation Results", "🏗️ Architecture"])

    with tab1:
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("""
            ### Detected Threat Signals
            | Module | Signal | Weight |
            |--------|--------|--------|
            | 🔫 YOLO Object | Weapon / dangerous object | 30% |
            | 🤜 MediaPipe Pose | Aggressive body pose | 15% |
            | 🏃 Action SVM+RF | Fight / suspicious motion | 35% |
            | 😰 FER Emotion | Fear / anger expression | 10% |
            | 👥 Proximity | Dangerous personal space | 10% |
            """)
        with col_r:
            st.markdown("""
            ### Environment Profiles
            - 🌐 **General** — Balanced thresholds
            - 🏫 **School** — Low risk tolerance
            - 🏥 **Hospital** — Sensitive alarms
            - 🏋️ **Gym** — High motion tolerance
            - 🛒 **Shopping Mall** — Shoplifting focused

            ### Explainability
            - Optical flow motion heatmap (per frame)
            - Risk contribution bar chart (5 modules)
            - Text explanation (per alert)
            """)

    with tab2:
        eval_csv = ROOT / "data" / "eval_final_v2.csv"
        if not eval_csv.exists():
            eval_csv = ROOT / "data" / "eval_3class_final.csv"

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Overall Accuracy", "72.4%",
                      help="339/468 correct — 468-video full dataset (156 per class)")
        col_m2.metric("Aggressive Recall", "79.5%",
                      help="F1=0.705 | Precision=63.3% | 156 aggressive videos")
        col_m3.metric("Suspicious Recall", "92.9%",
                      help="F1=0.901 | Precision=87.3% | UCF-Crime (Burglary, Shoplifting, Stealing)")
        col_m4.metric("AUC-ROC (macro)", "0.857",
                      help="Macro OvR across 3 classes — Normal F1=0.534 | FAR=55.1%")

        g1, g2, g3 = st.columns(3)
        for img_name, col, caption in [
            ("confusion_matrix_guardeye.png", g1, "Confusion Matrix"),
            ("metrics_per_class.png",         g2, "Per-Class Metrics"),
            ("roc_curves_guardeye.png",        g3, "ROC Curves"),
        ]:
            img_path = ROOT / "data" / img_name
            if img_path.exists():
                col.image(str(img_path), caption=caption, use_container_width=True)

        if eval_csv.exists():
            df_eval = pd.read_csv(eval_csv)
            if len(df_eval) > 0:
                with st.expander("📄 Detailed Evaluation Results"):
                    if "correct" in df_eval.columns and "true_label" in df_eval.columns:
                        acc = (df_eval["correct"] == True).mean()
                        col_ea, col_eb, col_ec = st.columns(3)
                        col_ea.metric("Overall Accuracy", f"{acc:.1%}")
                        a_rows = df_eval[df_eval["true_label"] == "aggressive"]
                        s_rows = df_eval[df_eval["true_label"] == "suspicious"]
                        if len(a_rows):
                            col_eb.metric("Aggressive Recall",
                                          f"{(a_rows['predicted_label']=='aggressive').mean():.0%}")
                        if len(s_rows):
                            col_ec.metric("Suspicious Recall",
                                          f"{(s_rows['predicted_label']=='suspicious').mean():.0%}")
                    st.dataframe(df_eval, use_container_width=True)
            else:
                st.info("⏳ Evaluation running... Results will appear here when complete.")

    with tab3:
        st.markdown("""
        ```
        Video Frame
            │
            ├──► YOLOv8s ──────────────► Object Score  (0-1)  weight: 30%
            ├──► Weapon YOLOv8n ────────► Object Score  (boost)
            ├──► MediaPipe Pose ────────► Pose Score    (0-1)  weight: 15%
            ├──► FER / DeepFace ───────► Emotion Score (0-1)  weight: 10%
            ├──► Proximity Tracker ────► Proximity Score(0-1) weight: 10%
            └──► Action SVM+RF ────────► Action Score  (0-1)  weight: 35%
                    │                        │
                    │   [Context Modifier]    │
                    │   happy+aggressive→0.5x │
                    │   fear+aggressive→1.3x  │
                    │                        │
                    └──────────► Risk Scorer ◄┘
                                    │
                              Weighted Fusion
                              + Multi-signal rules
                                    │
                              Risk Score (0–1)
                              SAFE / LOW / MEDIUM / HIGH
                                    │
                              Alert System + Dashboard
        ```
        """)

    st.info("📂 Upload a video or select a sample from the left sidebar.")
    st.stop()

# ── Run Analysis ───────────────────────────────────────────────────────────────
if not run_btn:
    st.info("⬅️ Configure settings and click **Run Analysis**.")
    st.stop()

meta = get_video_metadata(video_path)
fps  = meta["fps"] or 25

analyzer = GuardEyeAnalyzer(enable_sound=False, operating_mode=operating_mode,
                             environment=environment)
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    st.error("Could not open video file.")
    st.stop()

# ── Live display placeholders ──────────────────────────────────────────────────
col_video, col_live = st.columns([2, 1])
with col_video:
    st.subheader("📹 Video Stream")
    frame_ph = st.empty()
    prog_ph  = st.empty()
with col_live:
    st.subheader("📊 Live Status")
    score_ph   = st.empty()
    level_ph   = st.empty()
    action_ph  = st.empty()
    modules_ph = st.empty()
    explain_ph = st.empty()

chart_ph = st.empty()
alert_ph = st.empty()

# ── Process ────────────────────────────────────────────────────────────────────
frame_results, alerts = [], []
frame_idx = analyzed = 0

ACTION_LABEL = {"normal":     "✅ Normal",
                "aggressive": "🥊 Aggressive",
                "suspicious": "⚠️ Suspicious",
                "panic":      "🆘 Panic"}
LEVEL_COLOR  = {"SAFE": "🟢", "LOW": "🟡", "MEDIUM": "🟠", "HIGH": "🔴"}

while analyzed < max_frames:
    ok, frame = cap.read()
    if not ok:
        break
    if frame_idx % frame_stride != 0:
        frame_idx += 1
        continue

    result = analyzer.process_frame(frame)
    score  = result["score_result"]["smoothed_score"]
    level  = result["score_result"]["level"]
    action = result["action_label"]
    ts     = round(frame_idx / fps, 2)
    bdown  = result["breakdown"]

    frame_results.append({
        "Time (s)":   ts,
        "Risk Score": round(score, 3),
        "Level":      level,
        "Action":     action,
        "Object":     round(bdown.get("object",    0), 3),
        "Pose":       round(bdown.get("pose",      0), 3),
        "Action_sc":  round(bdown.get("action",    0), 3),
        "Emotion":    round(bdown.get("emotion",   0), 3),
        "Proximity":  round(bdown.get("proximity", 0), 3),
    })

    # Video frame
    rgb = cv2.cvtColor(result["frame"], cv2.COLOR_BGR2RGB)
    frame_ph.image(rgb, channels="RGB", use_container_width=True)

    # Live metrics
    score_ph.metric("Risk Score",  f"{score:.3f}")
    level_ph.metric("Risk Level",  f"{LEVEL_COLOR.get(level,'')} {level}")
    action_ph.metric("Detection",  ACTION_LABEL.get(action, action))

    # Module contributions — updated every frame
    obj_s  = bdown.get("object",    0)
    pose_s = bdown.get("pose",      0)
    act_s  = bdown.get("action",    0)
    emo_s  = bdown.get("emotion",   0)
    prox_s = bdown.get("proximity", 0)

    def _bar(val, max_val=0.35):
        pct   = min(int(val / max_val * 100), 100)
        color = "#e74c3c" if val > 0.20 else "#e67e22" if val > 0.10 else "#3498db"
        return (f'<div style="background:#1e1e1e;border-radius:4px;height:10px;width:100%">'
                f'<div style="background:{color};width:{pct}%;height:10px;border-radius:4px"></div></div>')

    modules_ph.markdown(f"""
**🔍 Module Contributions**

🔫 YOLO Object &nbsp;&nbsp;`{obj_s:.3f}`
{_bar(obj_s)}

🧍 Pose (MediaPipe) &nbsp;&nbsp;`{pose_s:.3f}`
{_bar(pose_s)}

🏃 Action (SVM+RF) &nbsp;&nbsp;`{act_s:.3f}`
{_bar(act_s)}

😰 Emotion (FER) &nbsp;&nbsp;`{emo_s:.3f}`
{_bar(emo_s)}

👥 Proximity &nbsp;&nbsp;`{prox_s:.3f}`
{_bar(prox_s)}
""", unsafe_allow_html=True)

    explain_ph.markdown("**💡 Reasons:**\n" +
                        "\n".join(f"- {e}" for e in result["explanations"]))

    # Alerts
    if result["alert_triggered"]:
        alerts.append({
            "Time (s)": ts,
            "Level":    level,
            "Score":    round(score, 3),
            "Reason":   " | ".join(result["explanations"]),
        })

    # Live risk chart — refresh every 5 frames
    if len(frame_results) % 5 == 0 and len(frame_results) > 1:
        df = pd.DataFrame(frame_results)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df["Time (s)"], y=df["Risk Score"],
            mode="lines+markers", name="Risk Score",
            line=dict(color="#e74c3c", width=2),
            marker=dict(size=4),
        ))
        fig.add_hline(y=0.20, line_dash="dot", line_color="#e74c3c",
                      annotation_text="HIGH",   annotation_position="right")
        fig.add_hline(y=0.16, line_dash="dot", line_color="#e67e22",
                      annotation_text="MEDIUM", annotation_position="right")
        fig.add_hline(y=0.12, line_dash="dot", line_color="#f1c40f",
                      annotation_text="LOW",    annotation_position="right")
        for a in alerts:
            fig.add_vline(x=a["Time (s)"], line_color="red",
                          line_dash="dash", opacity=0.4)
        fig.update_layout(
            title="Risk Score Timeline",
            xaxis_title="Time (s)", yaxis_title="Risk Score",
            yaxis=dict(range=[0, 1]),
            height=300, margin=dict(l=40, r=40, t=40, b=40),
            plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            font_color="white",
        )
        chart_ph.plotly_chart(fig, use_container_width=True)

    if alerts:
        alert_ph.dataframe(pd.DataFrame(alerts), use_container_width=True)

    analyzed  += 1
    frame_idx += 1
    if meta["frame_count"]:
        prog_ph.progress(min(frame_idx / meta["frame_count"], 1.0),
                         text=f"{analyzed} frames analyzed")

cap.release()
prog_ph.success(f"✅ Analysis complete — {analyzed} frames processed.")

# ── Summary ────────────────────────────────────────────────────────────────────
st.divider()
st.subheader("📈 Analysis Summary")

df = pd.DataFrame(frame_results)

tta_val = None
for row in frame_results:
    if row["Level"] in ("HIGH", "MEDIUM"):
        tta_val = row["Time (s)"]
        break

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Frames Analyzed",   analyzed)
m2.metric("Avg Risk Score",    f"{df['Risk Score'].mean():.3f}")
m3.metric("Max Risk Score",    f"{df['Risk Score'].max():.3f}")
m4.metric("Total Alerts",      len(alerts))
m5.metric("HIGH Risk Frames",  int((df["Level"] == "HIGH").sum()))
m6.metric("⏱️ Time-to-Alert",   f"{tta_val}s" if tta_val else "—")

st.divider()

# Module contributions + risk distribution
st.subheader("🔬 Module Contributions & Risk Distribution")
cols_c, cols_d = st.columns(2)

with cols_c:
    modules  = ["Object", "Pose", "Action_sc", "Emotion", "Proximity"]
    labels   = ["Object", "Pose", "Action", "Emotion", "Proximity"]
    avg_vals = [df[m].mean() for m in modules]
    fig2 = go.Figure(go.Bar(
        x=labels, y=avg_vals,
        marker_color=["#e74c3c","#e67e22","#3498db","#9b59b6","#1abc9c"],
        text=[f"{v:.3f}" for v in avg_vals], textposition="outside",
    ))
    fig2.update_layout(title="Average Module Contribution", height=310,
                       plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                       font_color="white",
                       yaxis=dict(range=[0, max(avg_vals) * 1.5 + 0.01]))
    st.plotly_chart(fig2, use_container_width=True)

with cols_d:
    level_counts = df["Level"].value_counts().reset_index()
    level_counts.columns = ["Level", "Frame Count"]
    colors = {"SAFE":"#2ecc71","LOW":"#f1c40f","MEDIUM":"#e67e22","HIGH":"#e74c3c"}
    fig3 = px.pie(level_counts, values="Frame Count", names="Level",
                  color="Level", color_discrete_map=colors,
                  title="Risk Level Distribution", hole=0.35)
    fig3.update_layout(height=310, plot_bgcolor="#0e1117",
                       paper_bgcolor="#0e1117", font_color="white")
    st.plotly_chart(fig3, use_container_width=True)

# Action distribution + risk timeline
st.subheader("🎬 Action Distribution & Risk Timeline")
col_act, col_ts = st.columns([1, 2])

with col_act:
    act_counts = df["Action"].value_counts().reset_index()
    act_counts.columns = ["Action", "Frames"]
    act_colors = {"normal":"#2ecc71","aggressive":"#e74c3c",
                  "suspicious":"#e67e22","panic":"#9b59b6"}
    fig4 = px.bar(act_counts, x="Action", y="Frames",
                  color="Action", color_discrete_map=act_colors,
                  text="Frames", title="Action Distribution")
    fig4.update_layout(showlegend=False, height=300,
                       plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                       font_color="white")
    st.plotly_chart(fig4, use_container_width=True)

with col_ts:
    fig5 = go.Figure()
    color_map = {"SAFE":"#2ecc71","LOW":"#f1c40f","MEDIUM":"#e67e22","HIGH":"#e74c3c"}
    for lvl, grp in df.groupby("Level"):
        fig5.add_trace(go.Scatter(
            x=grp["Time (s)"], y=grp["Risk Score"],
            mode="markers", name=lvl,
            marker=dict(color=color_map.get(lvl,"#aaa"), size=6),
        ))
    fig5.add_trace(go.Scatter(
        x=df["Time (s)"], y=df["Risk Score"],
        mode="lines", showlegend=False,
        line=dict(color="rgba(255,255,255,0.25)", width=1),
    ))
    fig5.add_hline(y=0.20, line_dash="dot", line_color="#e74c3c",
                   annotation_text="HIGH")
    fig5.add_hline(y=0.16, line_dash="dot", line_color="#e67e22",
                   annotation_text="MED")
    for a in alerts:
        fig5.add_vline(x=a["Time (s)"], line_color="red",
                       line_dash="dash", opacity=0.3)
    fig5.update_layout(
        title="Risk Score Timeline (color = level)",
        xaxis_title="Time (s)", yaxis_title="Risk Score",
        yaxis=dict(range=[0, 1]), height=300,
        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
        font_color="white", margin=dict(l=40, r=40, t=40, b=40),
    )
    st.plotly_chart(fig5, use_container_width=True)

# Alert table
st.divider()
if alerts:
    st.subheader("🚨 Alert Log")
    alert_df = pd.DataFrame(alerts)
    st.dataframe(
        alert_df.style.map(
            lambda v: "background-color:#e74c3c;color:white" if v == "HIGH"
                 else "background-color:#e67e22;color:white" if v == "MEDIUM" else "",
            subset=["Level"]
        ),
        use_container_width=True,
    )
else:
    st.success("✅ No alerts triggered during analysis.")

# Downloads
st.divider()
col_dl1, col_dl2 = st.columns(2)
with col_dl1:
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Frame Results (CSV)", csv_data,
                       file_name="guardeye_results.csv", mime="text/csv",
                       use_container_width=True)
with col_dl2:
    if alerts:
        alert_csv = pd.DataFrame(alerts).to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Alert Log (CSV)", alert_csv,
                           file_name="guardeye_alerts.csv", mime="text/csv",
                           use_container_width=True)
