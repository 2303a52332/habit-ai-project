"""
generate_data.py
----------------
Generates a synthetic dataset for the Habit Tracker AI project.
Run this script first before training the model.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────
HABITS = ["studying", "exercise", "water_intake", "sleeping_on_time", "reading"]
MOODS  = ["bad", "neutral", "good", "excellent"]
N_ROWS = 2000   # enough rows for a stable model


def generate_dataset(n_rows: int = N_ROWS) -> pd.DataFrame:
    """
    Generate a realistic synthetic habit dataset.

    Each row represents one habit entry for one day.
    The 'success_today' column is the target label (1 = success, 0 = failure).
    """
    rows = []
    start_date = datetime(2023, 1, 1)

    for i in range(n_rows):
        # ── Date & habit ─────────────────────────────────────────────────────
        date        = start_date + timedelta(days=random.randint(0, 730))
        habit_name  = random.choice(HABITS)
        weekday     = date.weekday()   # 0 = Monday … 6 = Sunday

        # ── Behavioural features ─────────────────────────────────────────────
        sleep_hours     = round(random.uniform(4.0, 9.5), 1)
        screen_time     = round(random.uniform(1.0, 10.0), 1)
        mood            = random.choice(MOODS)
        stress_level    = random.randint(1, 10)
        energy_level    = random.randint(1, 10)
        previous_streak = random.randint(0, 30)
        exercise_done   = random.choice([0, 1])
        water_intake    = round(random.uniform(0.5, 4.0), 1)   # litres

        # ── Habit-specific target / completed counts ──────────────────────────
        target_count    = random.randint(1, 10)
        # Completion depends on behavioural factors (adds realism)
        completion_prob = (
            0.4
            + 0.08 * (sleep_hours - 4) / 5.5          # good sleep helps
            - 0.04 * (screen_time - 1) / 9.0           # high screen time hurts
            + 0.06 * ["bad","neutral","good","excellent"].index(mood) / 3
            - 0.05 * (stress_level - 1) / 9.0
            + 0.06 * (energy_level - 1) / 9.0
            + 0.04 * min(previous_streak, 10) / 10
            + 0.03 * exercise_done
            + 0.03 * (water_intake - 0.5) / 3.5
        )
        completion_prob = float(np.clip(completion_prob, 0.05, 0.95))
        completed_count = max(
            0,
            min(target_count, int(round(target_count * completion_prob + random.gauss(0, 0.5))))
        )

        # ── Target label ─────────────────────────────────────────────────────
        success_today = 1 if completed_count >= target_count else 0

        rows.append({
            "date"           : date.strftime("%Y-%m-%d"),
            "habit_name"     : habit_name,
            "target_count"   : target_count,
            "completed_count": completed_count,
            "success_today"  : success_today,
            "sleep_hours"    : sleep_hours,
            "screen_time"    : screen_time,
            "mood"           : mood,
            "stress_level"   : stress_level,
            "energy_level"   : energy_level,
            "previous_streak": previous_streak,
            "weekday"        : weekday,
            "exercise_done"  : exercise_done,
            "water_intake"   : water_intake,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Generating synthetic habit dataset …")
    df = generate_dataset(N_ROWS)
    df.to_csv("habit_data.csv", index=False)
    print(f"✅  Saved {len(df)} rows to habit_data.csv")
    print(df.head())
    print(f"\nSuccess rate: {df['success_today'].mean():.2%}")
