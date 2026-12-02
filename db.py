from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3


DATABASE_PATH = Path(__file__).with_name("users.db")


@contextmanager
def _connection():
    conn = sqlite3.connect(DATABASE_PATH)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            yield conn
    finally:
        conn.close()


def initialize_database():
    with _connection() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS students (
                   student_id INTEGER PRIMARY KEY,
                   username TEXT NOT NULL UNIQUE,
                   name TEXT NOT NULL
               )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS attempts (
                   attempt_id INTEGER PRIMARY KEY,
                   student INTEGER NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
                   question TEXT NOT NULL,
                   concept TEXT,
                   score REAL NOT NULL,
                   label TEXT NOT NULL,
                   time TEXT NOT NULL
               )"""
        )
        attempt_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(attempts)").fetchall()
        }
        if "concept" not in attempt_columns:
            conn.execute("ALTER TABLE attempts ADD COLUMN concept TEXT")
        conn.execute(
            """CREATE TABLE IF NOT EXISTS mastery (
                   student INTEGER NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
                   concept TEXT NOT NULL,
                   value REAL NOT NULL,
                   PRIMARY KEY (student, concept)
               )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS quiz_sessions (
                   session_id INTEGER PRIMARY KEY,
                   student INTEGER NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
                   completed_at TEXT NOT NULL,
                   UNIQUE (student, completed_at)
               )"""
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS quiz_sessions_by_student "
            "ON quiz_sessions (student, completed_at DESC)"
        )
        conn.execute(
            """INSERT OR IGNORE INTO quiz_sessions (student, completed_at)
               SELECT student, MIN(time)
               FROM attempts
               GROUP BY student, substr(time, 1, 19)"""
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS attempts_by_student_time "
            "ON attempts (student, time DESC)"
        )


def get_or_create_student(username, name):
    with _connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO students (username, name) VALUES (?, ?)",
            (username.casefold(), name),
        )
        row = conn.execute(
            "SELECT student_id, name FROM students WHERE username = ?",
            (username.casefold(),),
        ).fetchone()
    return row[0], row[1]


def update_student_name(student_id, name):
    with _connection() as conn:
        cursor = conn.execute(
            "UPDATE students SET name = ? WHERE student_id = ?",
            (name, student_id),
        )
        if cursor.rowcount != 1:
            raise LookupError(f"Student {student_id} does not exist")


def load_mastery(student_id):
    with _connection() as conn:
        rows = conn.execute(
            "SELECT concept, value FROM mastery WHERE student = ?",
            (student_id,),
        ).fetchall()
    return dict(rows)


def save_quiz_results(student_id, results, mastery_values):
    completed_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    attempts = [
        (
            student_id,
            question["question"],
            "|".join((question["subject"], question["topic"], question["concept"])),
            result["score"],
            result["label"],
            completed_at,
        )
        for question, result in results
    ]
    mastery_rows = [
        (student_id, concept, value) for concept, value in mastery_values.items()
    ]
    with _connection() as conn:
        conn.execute(
            "INSERT INTO quiz_sessions (student, completed_at) VALUES (?, ?)",
            (student_id, completed_at),
        )
        conn.executemany(
            "INSERT INTO attempts (student, question, concept, score, label, time) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            attempts,
        )
        conn.executemany(
            """INSERT INTO mastery (student, concept, value) VALUES (?, ?, ?)
               ON CONFLICT (student, concept)
               DO UPDATE SET value = excluded.value""",
            mastery_rows,
        )


def get_study_stats(student_id, today=None):
    today = today or datetime.now().astimezone().date()
    with _connection() as conn:
        rows = conn.execute(
            "SELECT completed_at FROM quiz_sessions WHERE student = ?",
            (student_id,),
        ).fetchall()

    completed_dates = [
        datetime.fromisoformat(row[0]).astimezone().date() for row in rows
    ]
    active_dates = set(completed_dates)
    streak_cursor = today if today in active_dates else today - timedelta(days=1)
    streak_days = 0
    while streak_cursor in active_dates:
        streak_days += 1
        streak_cursor -= timedelta(days=1)

    week_start = today - timedelta(days=today.weekday())
    quizzes_this_week = sum(
        week_start <= completed_date <= today for completed_date in completed_dates
    )
    return {
        "streak_days": streak_days,
        "quizzes_this_week": quizzes_this_week,
    }


def get_attempt_history(student_id):
    with _connection() as conn:
        return conn.execute(
            """SELECT time, question, score, label
               FROM attempts
               WHERE student = ?
               ORDER BY time DESC, attempt_id DESC""",
            (student_id,),
        ).fetchall()


def backfill_missing_concepts(question_concepts):
    with _connection() as conn:
        conn.executemany(
            "UPDATE attempts SET concept = ? WHERE question = ? AND concept IS NULL",
            [
                (concept, question)
                for question, concept in question_concepts.items()
            ],
        )


def get_weakest_concepts(limit=10):
    with _connection() as conn:
        return conn.execute(
            """SELECT concept, AVG(score) AS average_score, COUNT(*) AS attempt_count
               FROM attempts
               WHERE concept IS NOT NULL AND TRIM(concept) != ''
               GROUP BY concept
               ORDER BY average_score ASC, attempt_count DESC, concept
               LIMIT ?""",
            (limit,),
        ).fetchall()


def get_students_needing_help(threshold=0.6):
    with _connection() as conn:
        return conn.execute(
            """SELECT students.name, students.username,
                      AVG(attempts.score) AS average_score,
                      COUNT(*) AS attempt_count
               FROM attempts
               JOIN students ON students.student_id = attempts.student
               GROUP BY students.student_id, students.name, students.username
               HAVING AVG(attempts.score) < ?
               ORDER BY average_score ASC, students.name""",
            (threshold,),
        ).fetchall()


def clear_mastery(student_id):
    with _connection() as conn:
        conn.execute("DELETE FROM mastery WHERE student = ?", (student_id,))
