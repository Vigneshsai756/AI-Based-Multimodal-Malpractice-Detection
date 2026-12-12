import cv2
import time
import os
from ultralytics import YOLO
from utils.phone_utils import detect_person_phone, PHONE_CLASSES, PERSON_CLASS

def run_diagnostic():
    print("=" * 70)
    print("YOLO PHONE DETECTION DIAGNOSTIC UTILITY (10-SECOND LIVE PROFILER)")
    print("=" * 70)

    # 1. Inspect loaded model weights & COCO class mapping
    model_path = "yolov8n.pt"
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file {model_path} not found in workspace!")
        return

    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    model = YOLO(model_path)
    num_classes = len(model.names)

    print(f"\n[STEP 1: Model & Class Verification]")
    print(f"  Model File    : {model_path} ({model_size_mb:.2f} MB)")
    print(f"  Total Classes : {num_classes} classes in vocabulary")
    print(f"  COCO Class 67 : '{model.names.get(67)}' (Target: 'cell phone') -> {'CORRECT' if model.names.get(67) == 'cell phone' else 'MISMATCH'}")
    print(f"  COCO Class 65 : '{model.names.get(65)}' (Target: 'remote')     -> {'CORRECT' if model.names.get(65) == 'remote' else 'MISMATCH'}")
    print(f"  COCO Class 0  : '{model.names.get(0)}' (Target: 'person')     -> {'CORRECT' if model.names.get(0) == 'person' else 'MISMATCH'}")

    print(f"\n[STEP 2: Architecture Data Flow Check]")
    print(f"  Upstream   : app.py calls process_multi_student(frame)")
    print(f"  Producer   : process_multi_student calls detect_person_phone(frame) in utils/phone_utils.py")
    print(f"  Downstream : phone_utils.py returns phone_boxes -> multi_student.py checks overlap -> rule_engine.py confirms violations.")

    print(f"\n[STEP 3: 10-Second Live Frame-by-Frame Detection Profiling]")
    print("  Opening camera... Please hold your phone clearly in view of the webcam.")
    print("  Logging raw detections (ALL classes + confidence scores) for every frame.\n")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam (index 0).")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    start_time = time.time()
    duration = 10.0  # 10 seconds
    frame_idx = 0

    total_frames = 0
    frames_with_phone_raw = 0
    frames_with_phone_filtered = 0
    max_phone_conf = 0.0

    while time.time() - start_time < duration:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue

        frame_idx += 1
        total_frames += 1
        elapsed = time.time() - start_time

        # Raw YOLO inference with ultra-low confidence threshold (conf=0.01)
        raw_results = model(frame, conf=0.01, verbose=False)
        raw_boxes = raw_results[0].boxes if raw_results and len(raw_results) > 0 else []

        raw_detections = []
        phone_detections_before = []

        for b in raw_boxes:
            c = int(b.cls[0])
            score = float(b.conf[0])
            c_name = model.names.get(c, str(c))
            raw_detections.append(f"{c_name}:{score:.3f}")

            if c in PHONE_CLASSES:
                phone_detections_before.append((c_name, score))
                if score > max_phone_conf:
                    max_phone_conf = score

        if phone_detections_before:
            frames_with_phone_raw += 1

        # Now test proctoring pipeline threshold filter in utils/phone_utils.py
        _, person_count, phone_detected, phone_boxes, _ = detect_person_phone(frame, person_conf=0.40, phone_conf=0.15)
        if phone_detected:
            frames_with_phone_filtered += 1

        phone_after_str = f"DETECTED ({len(phone_boxes)} boxes)" if phone_detected else "NONE"
        phone_before_str = f"{phone_detections_before}" if phone_detections_before else "None"

        print(f"[Frame {frame_idx:03d} | {elapsed:.1f}s] Raw Detections: [{', '.join(raw_detections) if raw_detections else 'EMPTY'}]")
        print(f"   -> BEFORE filter (any conf): {phone_before_str}")
        print(f"   -> AFTER filter (conf >= 0.15): {phone_after_str}")

        # Show live visual debug
        display_frame = frame.copy()
        if phone_detected:
            for (px1, py1, px2, py2) in phone_boxes:
                cv2.rectangle(display_frame, (px1, py1), (px2, py2), (0, 0, 255), 2)
                cv2.putText(display_frame, "PHONE DETECTED", (px1, max(20, py1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(display_frame, f"Diagnostic: {duration - elapsed:.1f}s remaining", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Phone Detection Diagnostic (10s)", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 70)
    print("10-SECOND DIAGNOSTIC RUN SUMMARY")
    print("=" * 70)
    print(f"Total Frames Processed        : {total_frames}")
    print(f"Frames with Raw Phone Candidate: {frames_with_phone_raw} / {total_frames}")
    print(f"Frames with Filtered Phone    : {frames_with_phone_filtered} / {total_frames}")
    print(f"Peak Phone Confidence Observed : {max_phone_conf:.4f}")
    print("=" * 70)

if __name__ == "__main__":
    run_diagnostic()
