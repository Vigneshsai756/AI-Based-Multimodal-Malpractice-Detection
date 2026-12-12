import csv
import os
from datetime import datetime
import config

CSV_FILE = str(config.CSV_FILE)

HEADERS = [
    "Timestamp",
    "Video_Time",
    "Source",
    "Student ID",
    "Violation",
    "Risk",
    "Score",
    "Evidence Path"
]


def init_csv():
    """
    Initializes or migrates the CSV file to ensure all rows match the 8-column schema:
    Timestamp, Video_Time, Source, Student ID, Violation, Risk, Score, Evidence Path.
    """
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(HEADERS)
        return

    migrated_rows = [HEADERS]
    need_migration = False

    try:
        with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
            reader = csv.reader(file)
            rows = list(reader)

        if rows:
            header = rows[0]
            if "Video_Time" not in header or "Source" not in header:
                need_migration = True

            for row in rows[1:]:
                if not row:
                    continue
                if len(row) == 8:
                    migrated_rows.append(row)
                elif len(row) == 6:
                    # 6-column: [Timestamp, Student ID, Violation, Risk, Score, Evidence Path]
                    ts, sid, viol, risk, score, ev = row
                    migrated_rows.append([ts, "N/A", "webcam", sid, viol, risk, score, ev])
                    need_migration = True
                elif len(row) == 5:
                    # 5-column legacy: [Timestamp, Risk, Score, Violation, Evidence]
                    ts, risk, score, viol, ev = row
                    migrated_rows.append([ts, "N/A", "webcam", "Student 1", viol, risk, score, ev])
                    need_migration = True
                else:
                    need_migration = True

        if need_migration:
            with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerows(migrated_rows)
            print("[CSV Logger] Migrated database/violations.csv to 8-column schema (Video_Time, Source).")

    except Exception as e:
        print(f"[CSV Logger] Warning during CSV migration: {e}")


# Run migration automatically on module load
init_csv()


def log_to_csv(student_id, violation, risk, score, evidence_path, video_time="N/A", source="webcam"):
    """
    Appends a single violation entry to database/violations.csv with Video_Time and Source.
    """
    # Handle legacy call where first argument was risk
    if student_id in ["LOW", "MEDIUM", "HIGH"] and isinstance(violation, (int, float)):
        risk_val = student_id
        score_val = violation
        violation_val = risk
        evidence_val = score
        student_id, violation, risk, score, evidence_path = "Student 1", violation_val, risk_val, score_val, evidence_val

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(CSV_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            timestamp,
            video_time,
            source,
            student_id,
            violation,
            risk,
            score,
            evidence_path
        ])

    print(f"[CSV] Logged: [{student_id}] {violation} (Risk: {risk}, Score: {score}, Time: {video_time})")