"""
database.py
-----------
All SQLite operations for the Habit Tracker project.
The database file (habit_tracker.db) is created automatically.
"""

import sqlite3
import pandas as pd
from datetime import datetime

DB_FILE = "habit_tracker.db"


# ── Connection helper ─────────────────────────────────────────────────────────
def get_connection() -> sqlite3.Connection:
    """Return a connection to the SQLite database."""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row   # lets us access columns by name
    return conn


# ── Schema ────────────────────────────────────────────────────────────────────
def create_tables() -> None:
    """
    Create the habit_entries table if it doesn't already exist.
    Called once at app startup.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS habit_entries (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp        TEXT    NOT NULL,
            habit_name       TEXT    NOT NULL,
            target_count     INTEGER NOT NULL,
            completed_count  INTEGER NOT NULL,
            sleep_hours      REAL    NOT NULL,
            screen_time      REAL    NOT NULL,
            mood             TEXT    NOT NULL,
            stress_level     INTEGER NOT NULL,
            energy_level     INTEGER NOT NULL,
            previous_streak  INTEGER NOT NULL,
            weekday          INTEGER NOT NULL,
            exercise_done    INTEGER NOT NULL,
            water_intake     REAL    NOT NULL,
            prediction       INTEGER,
            success_prob     REAL
        )
    """)

    conn.commit()
    conn.close()


# ── Write ─────────────────────────────────────────────────────────────────────
def insert_entry(
    habit_name: str,
    target_count: int,
    completed_count: int,
    sleep_hours: float,
    screen_time: float,
    mood: str,
    stress_level: int,
    energy_level: int,
    previous_streak: int,
    weekday: int,
    exercise_done: int,
    water_intake: float,
    prediction: int = None,
    success_prob: float = None,
) -> None:
    """Insert one habit log entry into the database."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO habit_entries (
            timestamp, habit_name, target_count, completed_count,
            sleep_hours, screen_time, mood, stress_level,
            energy_level, previous_streak, weekday, exercise_done,
            water_intake, prediction, success_prob
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        habit_name, target_count, completed_count,
        sleep_hours, screen_time, mood, stress_level,
        energy_level, previous_streak, weekday, exercise_done,
        water_intake, prediction, success_prob,
    ))

    conn.commit()
    conn.close()


# ── Read ──────────────────────────────────────────────────────────────────────
def fetch_all_entries() -> pd.DataFrame:
    """Fetch all habit entries and return as a pandas DataFrame."""
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM habit_entries ORDER BY id DESC", conn)
    conn.close()
    return df


def fetch_recent_entries(n: int = 50) -> pd.DataFrame:
    """Return the most recent n entries."""
    conn = get_connection()
    df = pd.read_sql_query(
        f"SELECT * FROM habit_entries ORDER BY id DESC LIMIT {n}", conn
    )
    conn.close()
    return df


def get_entry_count() -> int:
    """Return total number of stored entries."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM habit_entries")
    count = cursor.fetchone()[0]
    conn.close()
    return count
