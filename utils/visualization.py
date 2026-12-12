import cv2
import numpy as np


def draw_multi_student_annotations(
    frame,
    students_data,
    collaboration_events,
    active_banner=None,
    running_events=None,
    progress_info=None
):
    """
    Renders visual bounding boxes, risk tags, student status overlays,
    collaboration indicators, top alert banner, running events list,
    and video progress bar directly onto the image frame.

    Parameters:
        frame (np.ndarray): Main video image frame.
        students_data (list of dict): Evaluated student dictionary list from rule engine.
        collaboration_events (list of dict): Detected collaboration events.
        active_banner (str, optional): Custom banner message (e.g., "SUSPICIOUS: Student 1 - Head Turned").
        running_events (list of str, optional): List of confirmed event strings so far.
        progress_info (dict, optional): Playback info: {'frame_idx', 'total_frames', 'fps', 'is_paused', 'video_time_str'}.

    Returns:
        np.ndarray: Annotated video frame ready for cv2.imshow / output.
    """
    annotated = frame.copy()
    h, w, _ = annotated.shape

    # Define color mappings for risk levels
    risk_colors = {
        "LOW": (0, 255, 0),       # Green
        "MEDIUM": (0, 255, 255),   # Yellow
        "HIGH": (0, 0, 255)       # Red
    }

    # 1. Annotate each student with bounding box and telemetry panel
    for student in students_data:
        student_id = student["student_id"]
        x1, y1, x2, y2 = student["box"]
        risk = student.get("risk", "LOW")
        score = student.get("score", 0)
        eye = student["eye_direction"]
        head = student["head_pose"]
        talking = student["talking"]
        phone = student["phone_detected"]
        phone_hand = student.get("phone_in_hand", False)
        violations = student.get("violations", [])

        box_color = risk_colors.get(risk, (0, 255, 0))

        # Draw main student bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

        # Draw Student ID title header badge above box
        header_text = f"{student_id} | Risk: {risk} ({score} pts)"
        (tw, th), _ = cv2.getTextSize(header_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, max(0, y1 - 25)), (x1 + tw + 10, max(25, y1)), box_color, -1)
        cv2.putText(
            annotated,
            header_text,
            (x1 + 5, max(18, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2
        )

        # Build telemetry text overlay inside/near bounding box (Eye / Head / Talking / Phone / Risk / Score)
        lines = [
            f"Eye: {eye}",
            f"Head: {head}",
            f"Talk: {talking}",
            f"Phone: {phone} (Hand: {phone_hand})",
            f"Score: {score} pts | Risk: {risk}"
        ]

        if violations:
            lines.append(f"VIOLATION: {', '.join(violations)}")

        # Draw compact semi-transparent backdrop for text panel inside student box
        panel_h = min(len(lines) * 20 + 10, y2 - y1 - 10)
        panel_w = min(250, x2 - x1 - 10)
        px1, py1 = x1 + 6, y1 + 6
        px2, py2 = px1 + panel_w, py1 + panel_h
        if px2 > px1 and py2 > py1 and px2 <= annotated.shape[1] and py2 <= annotated.shape[0]:
            sub = annotated[py1:py2, px1:px2]
            dark = np.zeros(sub.shape, dtype=np.uint8)
            annotated[py1:py2, px1:px2] = cv2.addWeighted(sub, 0.3, dark, 0.7, 1.0)
            cv2.rectangle(annotated, (px1, py1), (px2, py2), box_color, 1)

        panel_y = y1 + 24
        for line in lines:
            if panel_y + 10 > y2:
                break
            # Highlight violation line with bright red text
            text_color = (0, 0, 255) if "VIOLATION" in line else (240, 240, 240)
            cv2.putText(
                annotated,
                line,
                (px1 + 8, panel_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                text_color,
                2 if "VIOLATION" in line else 1
            )
            panel_y += 20

    # 2. Draw collaboration connections and indicators
    student_centers = {s["student_id"]: s["center"] for s in students_data}

    for collab in collaboration_events:
        sa = collab["student_a"]
        sb = collab["student_b"]

        if sa in student_centers and sb in student_centers:
            pt1 = student_centers[sa]
            pt2 = student_centers[sb]

            # Draw connecting collaboration line between students
            cv2.line(annotated, pt1, pt2, (255, 0, 255), 3)

            # Draw center warning text between students
            mid_x = (pt1[0] + pt2[0]) // 2
            mid_y = (pt1[1] + pt2[1]) // 2
            cv2.putText(
                annotated,
                "POSSIBLE COLLABORATION",
                (max(10, mid_x - 120), max(35, mid_y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

    # 3. Determine active banner text
    # Draw red banner at top of frame e.g. "SUSPICIOUS: Student 2 - Head Turned"
    banner_to_show = active_banner
    if not banner_to_show:
        # Check active violations among students
        active_student_violations = []
        for s in students_data:
            if s.get("violations"):
                for v in s["violations"]:
                    active_student_violations.append(f"{s['student_id']} - {v}")
        if active_student_violations:
            banner_to_show = f"SUSPICIOUS: {', '.join(active_student_violations)}"
        elif collaboration_events:
            c = collaboration_events[0]
            banner_to_show = f"SUSPICIOUS: Possible Collaboration ({c['student_a']} & {c['student_b']})"

    if banner_to_show:
        banner_h = 42
        cv2.rectangle(annotated, (0, 0), (w, banner_h), (0, 0, 200), -1)
        cv2.putText(
            annotated,
            banner_to_show.upper(),
            (max(20, w // 2 - int(len(banner_to_show) * 5.5)), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

    # 4. Corner Running List: "Events so far: 00:05 Student 2 Head Turned, 00:12 Student 2 Phone"
    if running_events:
        max_events = 5
        recent_events = running_events[-max_events:]
        card_w = min(480, w - 40)
        card_h = 30 + len(recent_events) * 20
        card_x1 = 20
        card_y2 = h - 50 if progress_info else h - 20
        card_y1 = card_y2 - card_h

        # Semi-transparent dark background card
        sub_img = annotated[max(0, card_y1):min(h, card_y2), max(0, card_x1):min(w, card_x1 + card_w)]
        black_rect = np.zeros(sub_img.shape, dtype=np.uint8)
        res = cv2.addWeighted(sub_img, 0.25, black_rect, 0.75, 1.0)
        annotated[max(0, card_y1):min(h, card_y2), max(0, card_x1):min(w, card_x1 + card_w)] = res
        cv2.rectangle(annotated, (card_x1, card_y1), (card_x1 + card_w, card_y2), (56, 189, 248), 1)

        cv2.putText(annotated, "Events so far:", (card_x1 + 10, card_y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 2)
        ey = card_y1 + 38
        for ev in recent_events:
            cv2.putText(annotated, f"• {ev}", (card_x1 + 12, ey), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
            ey += 20

    # 5. Bottom Progress Bar in Video File Mode
    if progress_info:
        cur_frame = progress_info.get("frame_idx", 0)
        tot_frames = progress_info.get("total_frames", 1)
        fps = progress_info.get("fps", 30.0)
        is_paused = progress_info.get("is_paused", False)
        v_time_str = progress_info.get("video_time_str", "00:00")

        dur_sec = tot_frames / fps if fps > 0 else 0
        dur_min = int(dur_sec // 60)
        dur_sec_rem = int(dur_sec % 60)
        dur_str = f"{dur_min:02d}:{dur_sec_rem:02d}"

        # Progress bar background
        bar_h = 24
        bar_y1 = h - bar_h
        cv2.rectangle(annotated, (0, bar_y1), (w, h), (18, 24, 38), -1)

        # Progress fill
        pct = min(1.0, max(0.0, cur_frame / tot_frames)) if tot_frames > 0 else 0.0
        fill_w = int(w * pct)
        cv2.rectangle(annotated, (0, bar_y1), (fill_w, h), (34, 197, 94), -1)

        # Progress text
        status_text = "PAUSED (Press Space)" if is_paused else "PLAYING"
        eta_sec = max(0, (tot_frames - cur_frame) / fps) if fps > 0 else 0
        eta_str = f"ETA: {int(eta_sec)}s"
        info_str = f"[{v_time_str} / {dur_str}] ({pct*100:.1f}%) | {status_text} | {eta_str} | [Space]: Pause | [Q]: Exit"
        cv2.putText(annotated, info_str, (20, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return annotated

