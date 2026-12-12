import time
import cv2
from ultralytics import YOLO
import config

# Load YOLO model once using configured model path
model = YOLO(config.YOLO_MODEL_PATH)

PERSON_CLASS = config.PERSON_CLASS
PHONE_CLASSES = config.PHONE_CLASSES
TARGET_CLASSES = [PERSON_CLASS] + PHONE_CLASSES

last_conf_log_time = 0.0


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


class PersonTracker:
    """
    Lightweight, zero-overhead IoU tracker for multi-student candidate tracking.
    Maintains persistent track IDs without the latency or threshold-dropping of ByteTrack.
    """
    def __init__(self, iou_thresh=0.30, max_lost=30):
        self.next_id = 1
        self.tracks = {}  # {track_id: {'box': box, 'conf': conf, 'lost': 0}}
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost

    def update(self, detected_persons):
        """
        detected_persons: list of ((x1, y1, x2, y2), conf)
        Returns: list of (track_id, (x1, y1, x2, y2), conf)
        """
        assigned = {}
        unmatched_indices = list(range(len(detected_persons)))

        # 1. Match active tracks against new detections with IoU
        for tid, tdata in list(self.tracks.items()):
            best_iou = 0.0
            best_idx = -1
            for idx in unmatched_indices:
                box, _ = detected_persons[idx]
                iou = compute_iou(tdata['box'], box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_iou >= self.iou_thresh:
                box, conf = detected_persons[best_idx]
                self.tracks[tid] = {'box': box, 'conf': conf, 'lost': 0}
                assigned[tid] = (box, conf)
                unmatched_indices.remove(best_idx)
            else:
                tdata['lost'] += 1
                if tdata['lost'] > self.max_lost:
                    del self.tracks[tid]

        # 2. Assign new unique track ID for newly detected students
        for idx in unmatched_indices:
            box, conf = detected_persons[idx]
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {'box': box, 'conf': conf, 'lost': 0}
            assigned[tid] = (box, conf)

        # Sort tracks by track_id for predictable rendering
        result = [(tid, assigned[tid][0], assigned[tid][1]) for tid in sorted(assigned.keys())]
        return result


person_tracker = PersonTracker()


def reset_tracker():
    """
    Resets ByteTrack state between video sessions so track IDs start fresh.
    """
    global model
    if hasattr(model, 'predictor') and model.predictor is not None:
        model.predictor = None
    if hasattr(person_tracker, 'tracks'):
        person_tracker.tracks = {}
        person_tracker.next_id = 1


def detect_person_phone(frame, person_conf=config.PERSON_CONF_THRESHOLD, phone_conf=config.PHONE_CONF_THRESHOLD):
    """
    High-accuracy person and mobile phone detector with native ByteTrack tracking.
    Uses model.track(..., tracker="bytetrack.yaml", persist=True) to track students persistently.
    Detects cell phones (class 67) and remotes (class 65) with configurable threshold.

    Returns:
        tuple:
            - annotated_frame (np.ndarray): Frame with detection overlay.
            - person_count (int): Number of detected persons.
            - phone_detected (bool): Whether any phone was detected.
            - phone_boxes (list of tuple): Bounding boxes of detected phones.
            - person_tracks (list of tuple): List of (track_id, (x1, y1, x2, y2), conf) for persons.
    """
    global last_conf_log_time

    min_det_conf = min(phone_conf, 0.15)
    
    # Run ByteTrack tracking on person and phone classes
    results = model.track(
        frame,
        classes=TARGET_CLASSES,
        conf=min_det_conf,
        tracker="bytetrack.yaml",
        persist=True,
        verbose=False
    )

    person_tracks = []
    unassigned_persons = []
    phone_detected = False
    phone_boxes = []
    phone_confs_before = []
    raw_detections = []

    if results and len(results) > 0 and len(results[0].boxes) > 0:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = model.names.get(cls, str(cls))
            raw_detections.append((cls, cls_name, round(conf, 3)))

            if cls in PHONE_CLASSES:
                phone_confs_before.append(round(conf, 3))
                if conf >= phone_conf:
                    phone_detected = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    phone_boxes.append((x1, y1, x2, y2))

            elif cls == PERSON_CLASS and conf >= person_conf:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                tid = int(box.id[0]) if (box.id is not None and len(box.id) > 0) else None
                if tid is not None:
                    person_tracks.append((tid, (x1, y1, x2, y2), conf))
                else:
                    unassigned_persons.append(((x1, y1, x2, y2), conf))

    # Fallback to PersonTracker IoU matching if ByteTrack hasn't assigned an ID yet
    if unassigned_persons:
        fallback_tracks = person_tracker.update(unassigned_persons)
        existing_ids = {t[0] for t in person_tracks}
        for (f_id, f_box, f_conf) in fallback_tracks:
            # Avoid ID collision
            while f_id in existing_ids:
                f_id += 10
            existing_ids.add(f_id)
            person_tracks.append((f_id, f_box, f_conf))

    # Sort tracks deterministically by track_id
    person_tracks = sorted(person_tracks, key=lambda x: x[0])
    person_count = len(person_tracks)

    # Diagnostic console telemetry (guarded by DEBUG flag)
    curr_time = time.time()
    if config.DEBUG and (curr_time - last_conf_log_time >= 1.5):
        if phone_confs_before:
            print(f"[YOLO Phone Conf] Phone detections BEFORE filter: {phone_confs_before} | AFTER filter ({phone_conf}): {len(phone_boxes) > 0} ({len(phone_boxes)} boxes)")
        else:
            print(f"[YOLO Phone Conf] Raw detections: {raw_detections} | No phone candidates (threshold: {phone_conf})")
        last_conf_log_time = curr_time

    annotated_frame = frame.copy()
    for (px1, py1, px2, py2) in phone_boxes:
        cv2.rectangle(annotated_frame, (px1, py1), (px2, py2), (0, 0, 255), 2)
        cv2.putText(annotated_frame, "Phone", (px1, max(15, py1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    return (
        annotated_frame,
        person_count,
        phone_detected,
        phone_boxes,
        person_tracks
    )



def detect_phone_in_crop(crop_frame, phone_conf=0.15):
    """
    Runs YOLO on a cropped student region to detect phones missed in full-frame downsampling.
    """
    if crop_frame is None or crop_frame.size == 0:
        return False, []

    results = model(crop_frame, verbose=False)
    phone_detected = False
    phone_boxes = []

    if results and len(results) > 0:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls in PHONE_CLASSES and conf >= phone_conf:
                phone_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                phone_boxes.append((x1, y1, x2, y2))

    return phone_detected, phone_boxes

