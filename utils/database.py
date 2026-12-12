import sqlite3
import os
import config

DB_NAME = str(config.DB_FILE)


def create_database():
    """
    Creates SQLite database table 'violations' with multi-student support.
    """
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS violations(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        student_id TEXT,
        risk TEXT,
        score INTEGER,
        violation TEXT,
        evidence TEXT
    )
    """)

    # Ensure student_id column exists if upgrading an old database schema
    cursor.execute("PRAGMA table_info(violations)")
    columns = [column[1] for column in cursor.fetchall()]
    if "student_id" not in columns:
        cursor.execute("ALTER TABLE violations ADD COLUMN student_id TEXT DEFAULT 'Student 1'")

    conn.commit()
    conn.close()


def insert_violation(timestamp, student_id, risk, score, violation, evidence):
    """
    Inserts a confirmed violation record into the SQLite database.

    Parameters:
        timestamp (str): Formatted timestamp string.
        student_id (str): Student identifier.
        risk (str): Risk level ("LOW", "MEDIUM", "HIGH").
        score (int): Malpractice score.
        violation (str): Description of violation.
        evidence (str): Path to evidence image.
    """
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO violations
        (timestamp, student_id, risk, score, violation, evidence)
        VALUES(?, ?, ?, ?, ?, ?)
    """, (
        timestamp,
        student_id,
        risk,
        score,
        violation,
        evidence
    ))

    conn.commit()
    conn.close()