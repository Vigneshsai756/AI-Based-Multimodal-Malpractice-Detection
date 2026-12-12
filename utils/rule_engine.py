import time
import config

# Dictionary storing timer start timestamps for active violations
# Key structure: student_id:violation_name or "collaboration:pair_key"
violation_timers = {}
last_active_time = {}

# Minimum persistent duration (seconds) required before confirming a violation (sourced from config)
persistence_seconds = getattr(config, "persistence_seconds", 3)
CONFIRM_TIME = persistence_seconds


def reset_rule_engine():
    """
    Clears all active violation timers and tracking timestamps for a clean video session.
    """
    global violation_timers, last_active_time
    violation_timers.clear()
    last_active_time.clear()


def calculate_score(
    person_count,
    phone_detected,
    phone_in_hand,
    eye_direction,
    head_pose,
    talking,
    face_covered
):
    """
    Legacy single-student risk score and violation calculation function.
    Maintained for backward compatibility.
    """
    score = 0
    violations = []
    current_time = time.time()

    def check_violation(name, points):
        nonlocal score
        if name not in violation_timers:
            violation_timers[name] = current_time

        elapsed = current_time - violation_timers[name]
        if elapsed >= CONFIRM_TIME:
            score += points
            violations.append(name)
        return elapsed

    active = []
    if person_count > 1:
        active.append("Multiple People")
    if phone_detected:
        active.append("Phone Detected")
    if phone_in_hand:
        active.append("Phone In Hand")
    if eye_direction != "CENTER" and eye_direction != "NO FACE":
        active.append("Looking Away")
    if head_pose != "CENTER" and head_pose != "NO FACE":
        active.append("Head Turned")
    if talking:
        active.append("Talking")
    if face_covered:
        active.append("Face Covered")

    for key in list(violation_timers.keys()):
        if key not in active:
            del violation_timers[key]

    if person_count > 1:
        check_violation("Multiple People", config.POINT_MULTIPLE_PEOPLE)
    if phone_detected:
        check_violation("Phone Detected", config.POINT_PHONE_DETECTED)
    if phone_in_hand:
        check_violation("Phone In Hand", config.POINT_PHONE_IN_HAND)
    if eye_direction in ["LEFT", "RIGHT", "UP"]:
        check_violation("Looking Away", config.POINT_LOOKING_AWAY)
    if head_pose in ["LEFT", "RIGHT", "UP"]:
        check_violation("Head Turned", config.POINT_HEAD_TURNED)
    if talking:
        check_violation("Talking", config.POINT_TALKING)
    if face_covered:
        check_violation("Face Covered", config.POINT_FACE_COVERED)

    if score >= config.RISK_HIGH_THRESHOLD:
        risk = "HIGH"
    elif score >= config.RISK_MEDIUM_THRESHOLD:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return score, risk, violations, violation_timers


def process_multi_student_rules(students_data, global_phone_boxes=None, current_time=None):
    """
    Evaluates individual student risk scores, active violations, and multi-student
    collaboration events ("Possible Collaboration") across all detected students.
    Accepts explicit current_time (video time or real time) to keep timers 100% deterministic.

    Parameters:
        students_data (list of dict): List of student data dictionaries from process_multi_student.
        global_phone_boxes (list of tuple, optional): All detected phone bounding boxes in global frame.
        current_time (float, optional): Timestamp in seconds (video time or time.time()).

    Returns:
        tuple:
            - evaluated_students (list of dict): List of updated student info dicts with 'score', 'risk', 'violations'.
            - collaboration_events (list of dict): List of detected collaboration events with details.
    """
    if current_time is None:
        current_time = time.time()

    evaluated_students = []
    active_keys = set()
    grace_period = getattr(config, "TIMER_GRACE_PERIOD", 0.8)

    # 1. Process individual student violations & risk scores
    for student in students_data:
        student_id = student["student_id"]
        eye = student["eye_direction"]
        head = student["head_pose"]
        talking = student["talking"]
        phone_det = student["phone_detected"]
        phone_in_hand = student["phone_in_hand"]
        hand_near_ear = student.get("hand_near_ear", False)
        eyes_away = student.get("eyes_away_from_book", False)
        face_covered = student["face_covered"]

        active_student_violations = []

        # Phone rules (Severe)
        if phone_in_hand:
            active_student_violations.append(("Phone In Hand", config.POINT_PHONE_IN_HAND))
        elif phone_det:
            active_student_violations.append(("Phone Detected", config.POINT_PHONE_DETECTED))
        elif hand_near_ear:
            # Phone-to-ear fallback (Phase 4 D)
            active_student_violations.append(("Possible Phone Call", getattr(config, "POINT_POSSIBLE_PHONE_CALL", 8)))

        # Talking rule
        if talking:
            active_student_violations.append(("Talking", config.POINT_TALKING))

        # Head / Gaze rules
        if head in ["LEFT", "RIGHT", "UP"]:
            active_student_violations.append(("Head Turned", config.POINT_HEAD_TURNED))

        if eye in ["LEFT", "RIGHT", "UP"]:
            active_student_violations.append(("Looking Away", config.POINT_LOOKING_AWAY))

        # Extra Rule: Eyes Away From Book (Phase 5)
        if eyes_away and head == "CENTER" and eye != "CENTER":
            active_student_violations.append(("Eyes Away From Book", getattr(config, "POINT_EYES_AWAY_FROM_BOOK", 3)))

        # Face covered / face not visible (Phase 5)
        if face_covered:
            active_student_violations.append(("Candidate Left Camera / Face Not Visible", getattr(config, "POINT_FACE_NOT_VISIBLE", 5)))

        score = 0
        confirmed_violations = []

        for v_name, points in active_student_violations:
            timer_key = f"{student_id}:{v_name}"
            active_keys.add(timer_key)
            last_active_time[timer_key] = current_time

            if timer_key not in violation_timers:
                violation_timers[timer_key] = current_time

            elapsed = current_time - violation_timers[timer_key]
            
            # Check confirmation window (persistence_seconds)
            req_time = getattr(config, "FACE_NOT_VISIBLE_SECONDS", CONFIRM_TIME) if "Face Not Visible" in v_name else CONFIRM_TIME
            if elapsed >= req_time:
                score += points
                confirmed_violations.append(v_name)

        if score >= config.RISK_HIGH_THRESHOLD:
            risk = "HIGH"
        elif score >= config.RISK_MEDIUM_THRESHOLD:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        student_copy = dict(student)
        student_copy["score"] = score
        student_copy["risk"] = risk
        student_copy["violations"] = confirmed_violations
        evaluated_students.append(student_copy)

    # 2. Check collaboration rules between all student pairs
    collaboration_events = []
    num_students = len(evaluated_students)

    for i in range(num_students):
        for j in range(i + 1, num_students):
            s1 = evaluated_students[i]
            s2 = evaluated_students[j]

            s1_id = s1["student_id"]
            s2_id = s2["student_id"]
            pair_key = f"collaboration:{s1_id}_{s2_id}"

            # Identify left vs right student dynamically by horizontal center
            s1_cx = s1["center"][0] if "center" in s1 else (s1["box"][0] + s1["box"][2]) / 2.0
            s2_cx = s2["center"][0] if "center" in s2 else (s2["box"][0] + s2["box"][2]) / 2.0
            if s1_cx <= s2_cx:
                left_student, right_student = s1, s2
            else:
                left_student, right_student = s2, s1

            is_collaborating = False
            reasons = []

            # Rule A: Looking towards peer
            # Left student looking towards the right
            left_looking_right = (left_student["eye_direction"] == "RIGHT" or left_student["head_pose"] == "RIGHT")
            # Right student looking towards the left (or turned far left where face is profile)
            right_looking_left = (
                right_student["eye_direction"] == "LEFT" 
                or right_student["head_pose"] == "LEFT"
                or (right_student["face_covered"] and right_student["box"][0] > left_student["box"][2])
            )

            if left_looking_right and right_looking_left:
                is_collaborating = True
                reasons.append("Mutual direct eye/head contact")

            # Rule B: Talking
            if left_student["talking"] and right_student["talking"]:
                is_collaborating = True
                reasons.append("Both students talking simultaneously")
            elif (left_student["talking"] or right_student["talking"]) and (left_looking_right or right_looking_left):
                is_collaborating = True
                reasons.append("Talking while turned toward peer")

            # Rule D: Phone shared between students
            if global_phone_boxes:
                s1_box = left_student["box"]
                s2_box = right_student["box"]
                for (px1, py1, px2, py2) in global_phone_boxes:
                    p_center_x = (px1 + px2) / 2.0
                    if s1_box[0] <= p_center_x <= s2_box[2]:
                        is_collaborating = True
                        reasons.append("Phone detected between students")
                        break

            if is_collaborating:
                active_keys.add(pair_key)
                last_active_time[pair_key] = current_time

                if pair_key not in violation_timers:
                    violation_timers[pair_key] = current_time

                elapsed = current_time - violation_timers[pair_key]
                if elapsed >= CONFIRM_TIME:
                    collaboration_events.append({
                        "student_a": s1_id,
                        "student_b": s2_id,
                        "violation": "Possible Collaboration",
                        "risk": "HIGH" if ("Both talking" in "".join(reasons) or "Phone" in "".join(reasons)) else "MEDIUM",
                        "score": config.POINT_COLLABORATION,
                        "reasons": reasons,
                        "pair_key": pair_key
                    })

    # Cleanup inactive violation timers with flicker grace period
    for key in list(violation_timers.keys()):
        if key not in active_keys:
            if (current_time - last_active_time.get(key, 0)) > grace_period:
                del violation_timers[key]
                if key in last_active_time:
                    del last_active_time[key]

    return evaluated_students, collaboration_events