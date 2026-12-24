import cv2
import numpy as np
from ultralytics import YOLO

# Load your custom trained model (change to 'best.pt' once downloaded from Colab)
model = YOLO("best.pt")

# Scoring weights tailored for bulk market quality & shelf life
CLASS_WEIGHTS = {
    "unripe": 1.0,
    "half_ripe": 1.0,
    "ripe": 0.85,
    "mold": 0.15,
    "rotten": 0.0,
}

def analyze_batch(image_bytes, transit_hours=24):
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    results = model(img, conf=0.35)[0]
    annotated_img = results.plot()

    counts = {k: 0 for k in CLASS_WEIGHTS}
    total_items = len(results.boxes)

    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        if label in counts:
            counts[label] += 1

    if total_items == 0:
        return None, "No tomatoes detected. Move closer or improve lighting."

    # Calculate Batch Health Score (0 - 100%)
    weighted_sum = sum(counts[k] * CLASS_WEIGHTS[k] for k in counts)
    batch_score = round((weighted_sum / total_items) * 100, 1)

    # Contagion & Sorting Alert
    bad_count = counts["mold"] + counts["rotten"]
    if bad_count > 0:
        contagion_alert = (
            f"HIGH CONTAGION RISK: Remove {counts['mold']} moldy and "
            f"{counts['rotten']} rotten tomato(es) immediately before storage."
        )
    else:
        contagion_alert = "LOW RISK: Zero mold or rot detected in this scan."

    # Smart Transit & Shelf-Life Recommendation
    firm_ratio = (counts["unripe"] + counts["half_ripe"]) / total_items

    if batch_score < 65:
        transit_status = "REJECT / IMMEDIATE SORTING (High spoilage loss)"
    elif transit_hours >= 48 and firm_ratio >= 0.50:
        transit_status = "IDEAL FOR LONG TRANSIT (48-72h interstate survival)"
    elif transit_hours >= 48 and firm_ratio < 0.50:
        transit_status = "RISKY FOR LONG TRANSIT (Too many fully ripe tomatoes; sell locally within 24h)"
    else:
        transit_status = "SAFE FOR LOCAL SALE & SHORT TRANSIT (24-48h shelf life)"

    report = {
        "total_detected": total_items,
        "counts": counts,
        "batch_score": batch_score,
        "contagion_alert": contagion_alert,
        "transit_status": transit_status,
    }

    annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    return annotated_rgb, report
