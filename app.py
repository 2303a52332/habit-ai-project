"""
app.py
------
Main Streamlit application for the AI-Powered Habit Tracker.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

# Local modules
import database as db
import utils

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Habit Tracker",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (clean, college-demo friendly) ─────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .main-title {
        font-size: 2.4rem; font-weight: 700;
        background: linear-gradient(135deg, #4CAF50, #2196F3);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-title { color: #666; font-size: 1rem; margin-top: 4px; }

    .metric-card {
        background: #f8f9fa; border-radius: 12px;
        padding: 18px 22px; border-left: 5px solid #4CAF50;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    .metric-card h3 { margin: 0; font-size: 1.6rem; color: #2d2d2d; }
    .metric-card p  { margin: 4px 0 0; color: #777; font-size: 0.85rem; }

    .success-badge {
        background: #e8f5e9; color: #2e7d32;
        padding: 10px 20px; border-radius: 8px;
        font-size: 1.15rem; font-weight: 600;
        display: inline-block;
    }
    .risk-badge {
        background: #ffebee; color: #c62828;
        padding: 10px 20px; border-radius: 8px;
        font-size: 1.15rem; font-weight: 600;
        display: inline-block;
    }
    .rec-card {
        background: #fff8e1; border-left: 4px solid #FF9800;
        border-radius: 8px; padding: 12px 16px;
        margin-bottom: 10px; font-size: 0.95rem;
    }
    .section-header {
        font-size: 1.3rem; font-weight: 600;
        border-bottom: 2px solid #e0e0e0;
        padding-bottom: 6px; margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)


# ── Initialise DB and load model ──────────────────────────────────────────────
db.create_tables()
model = utils.load_model()


# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/brain.png", width=64)
    st.markdown("## 🧠 AI Habit Tracker")
    st.markdown("*Predict · Track · Improve*")
    st.markdown("---")

    page = st.radio(
        "Navigate to",
        ["🏠 Home", "📝 Log Habit & Predict", "📊 Dashboard", "🗄️ Database Records"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption(f"Total records stored: **{db.get_entry_count()}**")

    if model is None:
        st.error("⚠️ model.pkl not found.\nRun `python train_model.py` first.")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 – HOME
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown('<p class="main-title">🧠 AI-Powered Habit Tracker</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Behavioral Prediction & Personalized Recommendations</p>', unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Track</h3>
            <p>Log daily habits with behavioral context</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card" style="border-color:#2196F3;">
            <h3>🤖 Predict</h3>
            <p>Random Forest model predicts success probability</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card" style="border-color:#FF9800;">
            <h3>💡 Improve</h3>
            <p>Personalized recommendations based on your data</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("### How it works")
    st.markdown("""
    1. **Log your habit** – fill in the habit details and behavioral factors (sleep, mood, stress, etc.)
    2. **Get a prediction** – our Random Forest model estimates your success probability for today
    3. **Read recommendations** – actionable tips tailored to your current inputs
    4. **Track progress** – view charts and trends in the Dashboard
    """)

    st.markdown("### Habits you can track")
    habits = ["📚 Studying", "🏋️ Exercise", "💧 Water Intake", "😴 Sleeping on Time", "📖 Reading"]
    cols = st.columns(len(habits))
    for col, h in zip(cols, habits):
        col.info(h)

    st.markdown("### Tech Stack")
    st.code("Python · Streamlit · scikit-learn · pandas · matplotlib · SQLite · joblib", language="")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 – LOG HABIT & PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📝 Log Habit & Predict":
    st.markdown('<p class="section-header">📝 Log Habit & Get Prediction</p>', unsafe_allow_html=True)

    with st.form("habit_form"):
        st.markdown("#### Habit Details")
        col1, col2, col3 = st.columns(3)
        with col1:
            habit_name = st.selectbox(
                "Habit Name",
                ["studying", "exercise", "water_intake", "sleeping_on_time", "reading"],
            )
        with col2:
            target_count = st.number_input("Target Count", min_value=1, max_value=50, value=5)
        with col3:
            completed_count = st.number_input("Completed Count", min_value=0, max_value=50, value=3)

        st.markdown("#### Behavioral Factors")
        col4, col5, col6 = st.columns(3)
        with col4:
            sleep_hours  = st.slider("Sleep Hours",    min_value=0.0, max_value=12.0, value=7.0, step=0.5)
            screen_time  = st.slider("Screen Time (hrs)", min_value=0.0, max_value=12.0, value=4.0, step=0.5)
        with col5:
            mood         = st.selectbox("Mood", ["bad", "neutral", "good", "excellent"])
            stress_level = st.slider("Stress Level (1–10)", min_value=1, max_value=10, value=5)
        with col6:
            energy_level    = st.slider("Energy Level (1–10)", min_value=1, max_value=10, value=6)
            water_intake    = st.slider("Water Intake (L)",    min_value=0.0, max_value=5.0, value=2.0, step=0.25)

        col7, col8, col9 = st.columns(3)
        with col7:
            previous_streak = st.number_input("Previous Streak (days)", min_value=0, max_value=365, value=3)
        with col8:
            weekday = st.selectbox(
                "Today's Weekday",
                options=list(range(7)),
                format_func=lambda x: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][x],
            )
        with col9:
            exercise_done = st.radio("Exercise Done Today?", [0, 1],
                                     format_func=lambda x: "No" if x == 0 else "Yes",
                                     horizontal=True)

        submitted = st.form_submit_button("🚀 Log & Predict", use_container_width=True)

    # ── Prediction results ────────────────────────────────────────────────────
    if submitted:
        input_dict = {
            "habit_name"    : habit_name,
            "target_count"  : int(target_count),
            "completed_count": int(completed_count),
            "sleep_hours"   : float(sleep_hours),
            "screen_time"   : float(screen_time),
            "mood"          : mood,
            "stress_level"  : int(stress_level),
            "energy_level"  : int(energy_level),
            "previous_streak": int(previous_streak),
            "weekday"       : int(weekday),
            "exercise_done" : int(exercise_done),
            "water_intake"  : float(water_intake),
        }

        # ── Prediction ────────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 🤖 Prediction Result")

        if model is None:
            st.error("Model not loaded. Please run `python train_model.py` first.")
            prediction, prob = None, None
        else:
            prediction, prob = utils.predict_success(model, input_dict)

            pcol1, pcol2 = st.columns([1, 2])
            with pcol1:
                if prediction == 1:
                    st.markdown('<span class="success-badge">✅ Likely to Succeed</span>',
                                unsafe_allow_html=True)
                else:
                    st.markdown('<span class="risk-badge">⚠️ At Risk</span>',
                                unsafe_allow_html=True)
                st.metric("Success Probability", f"{prob*100:.1f}%")

            with pcol2:
                # Simple probability bar
                bar_color = "#4CAF50" if prediction == 1 else "#F44336"
                st.markdown(f"""
                <div style="background:#e0e0e0;border-radius:10px;height:28px;width:100%;overflow:hidden;">
                    <div style="background:{bar_color};width:{prob*100:.1f}%;height:100%;border-radius:10px;
                                display:flex;align-items:center;padding-left:10px;color:white;font-weight:600;font-size:0.9rem;">
                        {prob*100:.1f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.caption("Confidence bar")

        # ── Recommendations ───────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 💡 Personalized Recommendations")
        recs = utils.get_recommendations(input_dict)
        for rec in recs:
            st.markdown(f'<div class="rec-card">{rec}</div>', unsafe_allow_html=True)

        # ── Save to DB ────────────────────────────────────────────────────────
        db.insert_entry(
            habit_name=habit_name,
            target_count=int(target_count),
            completed_count=int(completed_count),
            sleep_hours=float(sleep_hours),
            screen_time=float(screen_time),
            mood=mood,
            stress_level=int(stress_level),
            energy_level=int(energy_level),
            previous_streak=int(previous_streak),
            weekday=int(weekday),
            exercise_done=int(exercise_done),
            water_intake=float(water_intake),
            prediction=prediction,
            success_prob=prob,
        )
        st.success("✅ Entry saved to database!")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 – DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    st.markdown('<p class="section-header">📊 Habit Analytics Dashboard</p>', unsafe_allow_html=True)

    df = db.fetch_all_entries()

    if df.empty:
        st.info("No data yet. Log some habits on the 'Log Habit & Predict' page first!")
    else:
        # ── KPI row ───────────────────────────────────────────────────────────
        total   = len(df)
        success = int(df["prediction"].sum()) if "prediction" in df.columns else 0
        rate    = success / total * 100 if total else 0
        avg_sleep = df["sleep_hours"].mean()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Entries",   total)
        k2.metric("Successful Days", success)
        k3.metric("Success Rate",    f"{rate:.1f}%")
        k4.metric("Avg Sleep",       f"{avg_sleep:.1f} hrs")

        st.markdown("---")

        # ── Charts ────────────────────────────────────────────────────────────
        col_a, col_b = st.columns(2)
        with col_a:
            fig1 = utils.chart_habit_success(df)
            if fig1:
                st.pyplot(fig1)
        with col_b:
            fig2 = utils.chart_weekly_trend(df)
            if fig2:
                st.pyplot(fig2)

        col_c, col_d = st.columns(2)
        with col_c:
            fig3 = utils.chart_avg_sleep(df)
            if fig3:
                st.pyplot(fig3)
        with col_d:
            fig4 = utils.chart_streak_distribution(df)
            if fig4:
                st.pyplot(fig4)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 – DATABASE RECORDS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🗄️ Database Records":
    st.markdown('<p class="section-header">🗄️ Stored Habit Records</p>', unsafe_allow_html=True)

    df = db.fetch_all_entries()

    if df.empty:
        st.info("No records found. Start logging habits!")
    else:
        # Filter
        col1, col2 = st.columns(2)
        with col1:
            habits_in_db = ["All"] + sorted(df["habit_name"].unique().tolist())
            selected_habit = st.selectbox("Filter by Habit", habits_in_db)
        with col2:
            pred_filter = st.selectbox(
                "Filter by Prediction",
                ["All", "Success (1)", "At Risk (0)"],
            )

        filtered = df.copy()
        if selected_habit != "All":
            filtered = filtered[filtered["habit_name"] == selected_habit]
        if pred_filter == "Success (1)":
            filtered = filtered[filtered["prediction"] == 1]
        elif pred_filter == "At Risk (0)":
            filtered = filtered[filtered["prediction"] == 0]

        st.markdown(f"Showing **{len(filtered)}** record(s)")

        # Display columns (prettified)
        display_cols = [
            "id", "timestamp", "habit_name", "target_count", "completed_count",
            "sleep_hours", "mood", "stress_level", "energy_level",
            "previous_streak", "prediction", "success_prob",
        ]
        show_df = filtered[[c for c in display_cols if c in filtered.columns]]

        # Format probability as percentage string
        if "success_prob" in show_df.columns:
            show_df = show_df.copy()
            show_df["success_prob"] = show_df["success_prob"].apply(
                lambda x: f"{x*100:.1f}%" if pd.notna(x) else "—"
            )

        st.dataframe(show_df, use_container_width=True, height=400)

        # Download button
        csv_data = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download as CSV",
            data=csv_data,
            file_name="habit_records_export.csv",
            mime="text/csv",
        )
