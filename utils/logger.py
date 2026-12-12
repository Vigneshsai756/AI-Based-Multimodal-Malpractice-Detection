from datetime import datetime
from utils.database import insert_violation


def log_violation(risk, score, violations, evidence_path):
    """
    Save detected violations to the SQLite database.
    """

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for violation in violations:

        insert_violation(
            timestamp=timestamp,
            risk=risk,
            score=score,
            violation=violation,
            evidence=evidence_path
        )