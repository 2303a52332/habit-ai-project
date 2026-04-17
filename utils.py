"""
utils.py
--------
Utility functions shared across the project:
  - load_model()
  - predict_success()
  - get_recommendations()
  - chart helpers
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

MODEL_FILE = "model.pkl"

# Columns the model expects (must match train_model.py)
CATEGORICAL_COLS = ["habit_name", "mood"]
NUMERIC_COLS = [
    "target_count", "completed_count", "sleep_hours", "screen_time",
    "stress_level", "energy_level", "previous_streak",
    "weekday", "exercise_done", "water_intake",
]


# ── Model ─────────────────────────────────────────────────────────────────────
def load_model():
    """
    Load the trained sklearn Pipeline from disk.
    Returns None and prints a warning if the file doesn't exist.
    """
    if not os.path.exists(MODEL_FILE):
        return None
    return joblib.load(MODEL_FILE)


def predict_success(model, input_dict: dict) -> tuple[int, float]:
    """
    Run inference on a single habit record.

    Parameters
    ----------
    model      : trained sklearn Pipeline
    input_dict : dictionary with all feature keys

    Returns
    -------
    (prediction, probability)
        prediction  – 1 (success) or 0 (at risk)
        probability – confidence score for class 1 (0.0 – 1.0)
    """
    df = pd.DataFrame([input_dict])[CATEGORICAL_COLS + NUMERIC_COLS]
    prediction  = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])
    return prediction, probability


# ── Recommendations ───────────────────────────────────────────────────────────
def get_recommendations(input_dict: dict) -> list[str]:
    """
    Generate personalised text recommendations based on the user's inputs.
    Each rule targets one specific behavioural pattern.
    """
    recs = []

    sleep         = input_dict.get("sleep_hours", 7)
    screen        = input_dict.get("screen_time", 3)
    stress        = input_dict.get("stress_level", 5)
    energy        = input_dict.get("energy_level", 5)
    water         = input_dict.get("water_intake", 2)
    streak        = input_dict.get("previous_streak", 0)
    exercise      = input_dict.get("exercise_done", 0)
    mood          = input_dict.get("mood", "neutral")
    target        = input_dict.get("target_count", 1)
    completed     = input_dict.get("completed_count", 0)

    # Sleep
    if sleep < 6:
        recs.append("😴 Your sleep is below 6 hours. Aim for 7–8 hours — sleep is the #1 predictor of habit success.")
    elif sleep < 7:
        recs.append("🌙 You're sleeping a bit under 7 hours. Even 30 extra minutes can improve focus and willpower.")

    # Screen time
    if screen > 7:
        recs.append("📵 Screen time is very high (>7 hrs). Try phone-free blocks of 1–2 hours during your habit window.")
    elif screen > 5:
        recs.append("📱 Reduce screen time by 1–2 hours. Use app timers or grayscale mode to cut usage naturally.")

    # Stress
    if stress >= 8:
        recs.append("🧘 Stress level is critical. Break your goal into micro-tasks and schedule a 10-minute decompression break.")
    elif stress >= 6:
        recs.append("😤 Moderate-to-high stress detected. Prioritise 2–3 habits only and postpone non-essential ones.")

    # Energy
    if energy <= 3:
        recs.append("⚡ Energy is very low. Shift demanding habits to a time of day when you usually feel more alert.")
    elif energy <= 5:
        recs.append("🔋 Energy could be higher. Try a short walk, cold water, or a healthy snack before your habit session.")

    # Water
    if water < 1.5:
        recs.append("💧 Water intake is low. Keep a 1-litre bottle visible — dehydration reduces concentration by up to 20%.")
    elif water < 2.0:
        recs.append("🥤 Aim for at least 2 litres of water per day to support focus and physical performance.")

    # Streak / consistency
    if streak == 0:
        recs.append("🚀 No current streak. Start with a tiny, 2-minute version of the habit today just to get moving.")
    elif streak < 3:
        recs.append("📈 Streak is still low. Attach your habit to an existing routine (e.g., after breakfast) to build momentum.")

    # Exercise
    if exercise == 0:
        recs.append("🏃 No exercise logged today. Even a 15-minute walk boosts dopamine and increases habit completion rates.")

    # Mood
    if mood == "bad":
        recs.append("💙 You're not feeling great today — that's okay. Lower the bar: partial completion still maintains the habit.")

    # Completion gap
    if target > 0 and completed < target:
        gap = target - completed
        recs.append(f"🎯 You're {gap} unit(s) short of your target. Schedule a specific time slot to close that gap tomorrow.")

    # All good
    if not recs:
        recs.append("🌟 Everything looks great! Keep up your current routine — you're well-positioned for success today.")

    return recs


# ── Charts ────────────────────────────────────────────────────────────────────
_PALETTE = ["#4CAF50", "#F44336", "#2196F3", "#FF9800", "#9C27B0"]


def chart_habit_success(df: pd.DataFrame):
    """Bar chart: success vs failure count per habit."""
    if df.empty or "habit_name" not in df.columns or "prediction" not in df.columns:
        return None

    grouped = df.groupby(["habit_name", "prediction"]).size().unstack(fill_value=0)
    grouped.columns = ["Failure" if c == 0 else "Success" for c in grouped.columns]

    fig, ax = plt.subplots(figsize=(7, 4))
    grouped.plot(kind="bar", ax=ax, color=["#F44336", "#4CAF50"], edgecolor="white", width=0.6)
    ax.set_title("Habit Success vs Failure Count", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Habit", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right", fontsize=9)
    ax.legend(fontsize=9)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    fig.tight_layout()
    return fig


def chart_weekly_trend(df: pd.DataFrame):
    """Line chart: number of successful entries per weekday."""
    if df.empty or "weekday" not in df.columns or "prediction" not in df.columns:
        return None

    day_map = {0:"Mon", 1:"Tue", 2:"Wed", 3:"Thu", 4:"Fri", 5:"Sat", 6:"Sun"}
    success_df = df[df["prediction"] == 1].copy()
    if success_df.empty:
        return None

    weekly = success_df.groupby("weekday").size().reindex(range(7), fill_value=0)
    weekly.index = [day_map[i] for i in weekly.index]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(weekly.index, weekly.values, marker="o", linewidth=2.5,
            color="#2196F3", markerfacecolor="#FF9800", markersize=8)
    ax.fill_between(weekly.index, weekly.values, alpha=0.15, color="#2196F3")
    ax.set_title("Weekly Success Trend", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Day of Week", fontsize=10)
    ax.set_ylabel("Successes", fontsize=10)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    fig.tight_layout()
    return fig


def chart_avg_sleep(df: pd.DataFrame):
    """Horizontal bar chart: average sleep hours per habit."""
    if df.empty or "habit_name" not in df.columns or "sleep_hours" not in df.columns:
        return None

    avg_sleep = df.groupby("habit_name")["sleep_hours"].mean().sort_values()

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.barh(avg_sleep.index, avg_sleep.values, color=_PALETTE[:len(avg_sleep)],
                   edgecolor="white", height=0.5)
    ax.bar_label(bars, fmt="%.1f h", padding=4, fontsize=9)
    ax.set_title("Average Sleep Hours per Habit", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Sleep (hours)", fontsize=10)
    ax.set_xlim(0, 11)
    fig.tight_layout()
    return fig


def chart_streak_distribution(df: pd.DataFrame):
    """Histogram of previous_streak values."""
    if df.empty or "previous_streak" not in df.columns:
        return None

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(df["previous_streak"], bins=20, color="#9C27B0", edgecolor="white", alpha=0.85)
    ax.set_title("Streak Distribution", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Previous Streak (days)", fontsize=10)
    ax.set_ylabel("Frequency", fontsize=10)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    fig.tight_layout()
    return fig
