import os
import pandas as pd

GROUND_TRUTH = {
    "clip1_normal_summary.csv": [],
    "clip2_headturning_summary.csv": ["Head Turned"],
    "clip3_usingphone_summary.csv": ["Phone In Hand"],
    "clip4_collaboration_summary.csv": ["Possible Collaboration"],
}

TP = FP = FN = TN = 0

for filename, expected_violations in GROUND_TRUTH.items():
    if not os.path.exists(filename):
        print(f"Skipping {filename} (not found)")
        continue

    df = pd.read_csv(filename)
    detected = df["Violation"].tolist() if "Violation" in df.columns else []

    if len(expected_violations) == 0:
        if len(detected) == 0:
            TN += 1
        else:
            FP += len(detected)
    else:
        for exp in expected_violations:
            if exp in detected:
                TP += 1
                detected.remove(exp)
            else:
                FN += 1
        FP += len(detected)

gt_events = TP + FN
precision = (TP / (TP + FP) * 100) if (TP + FP) > 0 else 0.0
recall = (TP / (TP + FN) * 100) if (TP + FN) > 0 else 0.0
f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
fpr = (FP / (FP + TN) * 100) if (FP + TN) > 0 else 0.0

print("\n--- COPY & PASTE INTO TABLE 4 IN OVERLEAF ---")
print(f"Number of ground-truth events & {gt_events} \\\\")
print(f"True positives (TP) & {TP} \\\\")
print(f"False positives (FP) & {FP} \\\\")
print(f"False negatives (FN) & {FN} \\\\")
print(f"True negatives (TN) & {TN} \\\\")
print(f"Precision (\\%) & {precision:.2f} \\\\")
print(f"Recall (\\%) & {recall:.2f} \\\\")
print(f"F1-score (\\%) & {f1:.2f} \\\\")
print(f"False-positive rate (\\%) & {fpr:.2f} \\\\")
