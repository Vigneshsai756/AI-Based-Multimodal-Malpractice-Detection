from utils.rule_engine import calculate_score, process_multi_student_rules

# Test legacy single-student scoring
score, risk, violations, timers = calculate_score(
    person_count=2,
    phone_detected=True,
    phone_in_hand=True,
    eye_direction="LEFT",
    head_pose="RIGHT",
    talking=True,
    face_covered=False
)

print("--- Single Student Test ---")
print("Score:", score)
print("Risk :", risk)
print("Violations:", violations)

# Test multi-student rules processing
sample_students = [
    {
        "student_id": "Student 1",
        "box": (10, 10, 100, 200),
        "eye_direction": "RIGHT",
        "head_pose": "RIGHT",
        "talking": True,
        "phone_detected": False,
        "phone_in_hand": False,
        "face_covered": False
    },
    {
        "student_id": "Student 2",
        "box": (150, 10, 250, 200),
        "eye_direction": "LEFT",
        "head_pose": "LEFT",
        "talking": True,
        "phone_detected": True,
        "phone_in_hand": True,
        "face_covered": False
    }
]

eval_students, collab_events = process_multi_student_rules(sample_students)

print("\n--- Multi-Student Rule Engine Test ---")
for s in eval_students:
    print(f"{s['student_id']}: Score={s['score']}, Risk={s['risk']}, Violations={s['violations']}")
print("Collaboration Events:", collab_events)