import cv2
import time
import os
import argparse
from pathlib import Path
import pandas as pd
import torch
from datetime import datetime
import config

# Import modular helper utilities
from utils.camera_stream import ThreadedCamera
from utils.multi_student import process_multi_student
from utils.rule_engine import process_multi_student_rules, reset_rule_engine, CONFIRM_TIME
from utils.phone_utils import reset_tracker
from utils.evidence import save_evidence, reset_evidence_state
from utils.csv_logger import log_to_csv, init_csv
from utils.database import create_database, insert_violation
from utils.visualization import draw_multi_student_annotations


def parse_arguments():
    parser = argparse.ArgumentParser(description="AI Multi-Student Proctoring System")
    parser.add_argument("--video", type=str, default=None, help="Path to exam video file (e.g. videos/clip1_normal.mp4)")
    parser.add_argument("--skip", type=int, default=1, help="Process every Nth frame (default: 1 = every frame)")
    parser.add_argument("--scale", type=float, default=None, help="Display window zoom factor (e.g. 0.75 for 75%% zoom; default: auto-fit to screen)")
    parser.add_argument("--no-display", action="store_true", help="Run without opening GUI window (for headless/batch evaluation)")
    return parser.parse_args()


def main():
    args = parse_arguments()

    print("=" * 70)
    print("AI MULTI-STUDENT PROCTORING SYSTEM - INITIALIZATION")
    print("=" * 70)

    # 1. Hardware & Model Device Diagnostics
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
    print(f"[Hardware] PyTorch Version: {torch.__version__} | Active Device: {device_name}")
    print(f"[Model] Active YOLO Variant: {config.YOLO_MODEL_PATH}")
    print(f"[Rule Engine] Active Confirmation Persistence Window (persistence_seconds): {config.persistence_seconds}s")

    # 2. Initialize Database & CSV schema
    create_database()
    init_csv()

    # 3. Reset persistent states across runs
    reset_tracker()
    reset_rule_engine()
    reset_evidence_state()

    # 4. Stream Source Selection (Video File vs Real-time Webcam)
    is_video_mode = args.video is not None
    video_source_name = "webcam"
    out_writer = None
    annotated_output_path = None
    summary_output_path = None
    summary_events = []
    running_events = []

    if is_video_mode:
        # Handle file paths and common typos (e.g., collabration vs collaboration)
        video_path = args.video
        if not os.path.exists(video_path):
            alt_path = video_path.replace("collabration", "collaboration") if "collabration" in video_path else video_path.replace("collaboration", "collabration")
            if os.path.exists(alt_path):
                video_path = alt_path
            else:
                print(f"[Error] Video file '{args.video}' not found.")
                return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[Error] Could not open video file '{video_path}'.")
            return

        v_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        v_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        v_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        v_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        v_duration_sec = v_total_frames / v_fps if v_fps > 0 else 0

        video_file_name = Path(video_path).stem
        video_source_name = video_file_name

        print(f"[Video Mode] Active File   : {video_path}")
        print(f"[Video Mode] Resolution    : {v_width}x{v_height}")
        print(f"[Video Mode] Frame Rate    : {v_fps:.2f} FPS")
        print(f"[Video Mode] Total Frames  : {v_total_frames} frames")
        print(f"[Video Mode] Duration      : {v_duration_sec:.2f}s ({int(v_duration_sec//60):02d}:{int(v_duration_sec%60):02d})")
        if args.skip > 1:
            print(f"[Video Mode] Skip Factor   : Processing every {args.skip} frame (timers remain video-accurate)")

        # Prepare output annotated video
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        annotated_output_path = config.OUTPUTS_DIR / f"{video_file_name}_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(str(annotated_output_path), fourcc, v_fps, (v_width, v_height))

        summary_output_path = config.OUTPUTS_DIR / f"{video_file_name}_summary.csv"

    else:
        # Webcam Mode
        threaded_cam = ThreadedCamera(src=config.CAMERA_INDEX, width=config.CAMERA_WIDTH, height=config.CAMERA_HEIGHT).start()
        if not threaded_cam.isOpened():
            print("[Error] Could not open camera feed.")
            return
        cap = threaded_cam
        print(f"[Webcam Mode] Real-time capture started on camera {config.CAMERA_INDEX} (1280x720 requested).")
        v_width = config.CAMERA_WIDTH
        v_height = config.CAMERA_HEIGHT
        v_fps = 30.0
        v_total_frames = 0

    print("-" * 70)
    print("PROCTORING SESSION STARTED - MONITORING CANDIDATES")
    print("-" * 70)

    window_name = "Multi-Student AI Proctoring System"
    if not args.no_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_idx = 0
    is_paused = False
    last_fps_log_time = 0.0
    fps_display = 0.0

    while True:
        if is_paused:
            key = cv2.waitKey(30) & 0xFF
            if key == ord(' '):
                is_paused = False
                print("[Playback] Resumed.")
            elif key == ord('q'):
                break
            continue

        t_frame_start = time.time()

        if is_video_mode:
            ret, frame = cap.read()
            if not ret or frame is None:
                # Video file reached end
                print("\n[Video Mode] Reached end of video file.")
                break
            frame_idx += 1
            if args.skip > 1 and (frame_idx % args.skip != 0):
                continue
            now = frame_idx / v_fps
            mm = int(now // 60)
            ss = int(now % 60)
            video_time_str = f"{mm:02d}:{ss:02d}"
        else:
            success, frame = cap.read()
            if not success or frame is None:
                time.sleep(0.005)
                continue
            frame_idx += 1
            now = time.time()
            video_time_str = datetime.now().strftime("%H:%M:%S")

        current_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # -------------------------------------------------------------
        # Step A: Multi-Student Detection & Tracking (Timed)
        # -------------------------------------------------------------
        _, students_data, phone_boxes, timings = process_multi_student(
            frame, return_timings=True
        )

        # -------------------------------------------------------------
        # Step B: Multi-Student Rule Engine & Collaboration (Timed)
        # -------------------------------------------------------------
        t_rules_start = time.time()
        eval_students, collab_events = process_multi_student_rules(
            students_data, phone_boxes, current_time=now
        )
        t_rules = time.time() - t_rules_start

        # -------------------------------------------------------------
        # Step C: Per-Student Evidence & Violation Logging
        # -------------------------------------------------------------
        for student in eval_students:
            student_id = student["student_id"]
            raw_tid = student.get("track_id", 1)
            bbox = student["box"]
            risk = student["risk"]
            score = student["score"]

            for violation in student["violations"]:
                # Draw person box and label on full resolution frame copy BEFORE saving evidence (Phase 4 B)
                ev_frame = frame.copy()
                box_color = (0, 255, 0) if risk == "LOW" else ((0, 255, 255) if risk == "MEDIUM" else (0, 0, 255))
                bx1, by1, bx2, by2 = bbox
                cv2.rectangle(ev_frame, (bx1, by1), (bx2, by2), box_color, 2)
                lbl = f"Student {raw_tid} | Risk: {risk} ({score} pts)"
                (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(ev_frame, (bx1, max(0, by1 - 25)), (bx1 + lw + 10, max(25, by1)), box_color, -1)
                cv2.putText(ev_frame, lbl, (bx1 + 5, max(18, by1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

                evidence_path = save_evidence(
                    ev_frame,
                    violation,
                    student_id=student_id,
                    current_time=now,
                    video_time_str=video_time_str
                )

                if evidence_path:
                    # Print single-line event notification to console as each event is confirmed
                    print(f"[{video_time_str}] Student {raw_tid} - {violation} - {risk}")

                    # Update running events list for live on-screen overlay
                    running_events.append(f"{video_time_str} Student {raw_tid} {violation}")

                    # Append to session summary events
                    summary_events.append({
                        "Video_Time": video_time_str,
                        "Student ID": student_id,
                        "Violation": violation,
                        "Risk": risk,
                        "Score": score,
                        "Evidence Path": evidence_path
                    })

                    # Log to CSV (with Video_Time and Source columns)
                    log_to_csv(
                        student_id=student_id,
                        violation=violation,
                        risk=risk,
                        score=score,
                        evidence_path=evidence_path,
                        video_time=video_time_str,
                        source=video_source_name
                    )

                    # Log to SQLite Database
                    insert_violation(
                        timestamp=current_timestamp,
                        student_id=student_id,
                        risk=risk,
                        score=score,
                        violation=violation,
                        evidence=evidence_path
                    )

        # -------------------------------------------------------------
        # Step D: Collaboration Evidence & Logging
        # -------------------------------------------------------------
        for collab in collab_events:
            collab_title = collab["violation"]  # "Possible Collaboration"
            c_risk = collab["risk"]
            c_score = collab["score"]
            pair_label = f"Collaboration ({collab['student_a']} & {collab['student_b']})"

            # Draw collaboration overlay on full frame for evidence
            ev_frame = frame.copy()
            ev_frame = draw_multi_student_annotations(ev_frame, eval_students, [collab])

            evidence_path = save_evidence(
                ev_frame,
                collab_title,
                student_id="Collaboration",
                current_time=now,
                video_time_str=video_time_str
            )

            if evidence_path:
                print(f"[{video_time_str}] {pair_label} - {collab_title} - {c_risk}")
                running_events.append(f"{video_time_str} {pair_label}")
                summary_events.append({
                    "Video_Time": video_time_str,
                    "Student ID": pair_label,
                    "Violation": collab_title,
                    "Risk": c_risk,
                    "Score": c_score,
                    "Evidence Path": evidence_path
                })
                log_to_csv(
                    student_id=pair_label,
                    violation=collab_title,
                    risk=c_risk,
                    score=c_score,
                    evidence_path=evidence_path,
                    video_time=video_time_str,
                    source=video_source_name
                )
                insert_violation(
                    timestamp=current_timestamp,
                    student_id=pair_label,
                    risk=c_risk,
                    score=c_score,
                    violation=collab_title,
                    evidence=evidence_path
                )

        # -------------------------------------------------------------
        # Step E: Visual Overlay & Rendering (Timed)
        # -------------------------------------------------------------
        t_vis_start = time.time()
        progress_info = {
            "frame_idx": frame_idx,
            "total_frames": v_total_frames,
            "fps": v_fps,
            "is_paused": is_paused,
            "video_time_str": video_time_str
        } if is_video_mode else None

        final_display = draw_multi_student_annotations(
            frame,
            eval_students,
            collab_events,
            running_events=running_events,
            progress_info=progress_info
        )

        t_total = time.time() - t_frame_start
        fps_instant = 1.0 / t_total if t_total > 0 else 0.0
        fps_display = 0.9 * fps_display + 0.1 * fps_instant if fps_display > 0 else fps_instant
        t_vis = time.time() - t_vis_start

        # Draw live FPS overlay
        cv2.putText(final_display, f"FPS: {fps_display:.1f}", (final_display.shape[1] - 120, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        # Write to annotated output video file
        if out_writer is not None:
            out_writer.write(final_display)

        # Diagnostic throughput report (guarded by DEBUG flag)
        curr_time = time.time()
        if config.DEBUG and (curr_time - last_fps_log_time >= 1.5):
            yolo_ms = timings["yolo"] * 1000
            mp_ms = timings["mediapipe"] * 1000
            rules_ms = t_rules * 1000
            vis_ms = t_vis * 1000
            total_ms = t_total * 1000
            print(f"[Throughput] Time: {video_time_str} | FPS: {fps_display:.1f} | Frame: {total_ms:.1f}ms (YOLO: {yolo_ms:.1f}ms | MediaPipe: {mp_ms:.1f}ms | Rules: {rules_ms:.1f}ms | Vis: {vis_ms:.1f}ms)")
            last_fps_log_time = curr_time

        if not args.no_display:
            # Rescale display frame so full HD 1080p fits comfortably on any screen without over-zooming
            if args.scale is not None and args.scale > 0:
                dw = int(final_display.shape[1] * args.scale)
                dh = int(final_display.shape[0] * args.scale)
                show_frame = cv2.resize(final_display, (dw, dh), interpolation=cv2.INTER_AREA)
            else:
                max_w, max_h = 1152, 648  # Comfortable 16:9 view that fits cleanly on any laptop/desktop screen
                if final_display.shape[1] > max_w or final_display.shape[0] > max_h:
                    fit_scale = min(max_w / final_display.shape[1], max_h / final_display.shape[0])
                    dw = int(final_display.shape[1] * fit_scale)
                    dh = int(final_display.shape[0] * fit_scale)
                    show_frame = cv2.resize(final_display, (dw, dh), interpolation=cv2.INTER_AREA)
                else:
                    show_frame = final_display

            cv2.imshow(window_name, show_frame)

            # Interactive user keyboard controls
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                is_paused = not is_paused
                print("[Playback] Paused." if is_paused else "[Playback] Resumed.")
            elif key == ord('q'):
                print("[System] Stop command received from user.")
                break

    # -------------------------------------------------------------
    # Session Cleanup & Final Summary Table
    # -------------------------------------------------------------
    cap.release()
    if out_writer is not None:
        out_writer.release()
        print(f"[System] Saved annotated video to: {annotated_output_path}")

    if not args.no_display:
        cv2.destroyAllWindows()

    print("\n" + "=" * 70)
    print(f"PROCTORING SESSION SUMMARY: {video_source_name.upper()}")
    print("=" * 70)

    if summary_events:
        print(f"{'Video Time':<12} | {'Candidate':<15} | {'Violation':<25} | {'Risk':<8} | {'Score'}")
        print("-" * 70)
        for ev in summary_events:
            print(f"{ev['Video_Time']:<12} | {ev['Student ID']:<15} | {ev['Violation']:<25} | {ev['Risk']:<8} | {ev['Score']} pts")
        print("-" * 70)
        print(f"Total Logged Incidents: {len(summary_events)}")

        # Save summary CSV
        if summary_output_path:
            summary_df = pd.DataFrame(summary_events)
            summary_df.to_csv(summary_output_path, index=False)
            print(f"[System] Saved video summary dataset to: {summary_output_path}")
    else:
        print("No suspicious malpractice events confirmed during this session.")
        if summary_output_path:
            empty_df = pd.DataFrame(columns=["Video_Time", "Student ID", "Violation", "Risk", "Score", "Evidence Path"])
            empty_df.to_csv(summary_output_path, index=False)
            print(f"[System] Saved clean video summary dataset to: {summary_output_path}")

    print("=" * 70)


if __name__ == "__main__":
    main()