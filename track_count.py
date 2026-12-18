import csv
from pathlib import Path
import cv2
from ultralytics import YOLO

WEIGHTS = "yolov8n.pt"
PRIMARY_SOURCE = "traffic_demo.mp4"
FALLBACK_SOURCE = "traffic_demo.mp4"
OUTPUT_VIDEO = "output.mp4"
DETECTIONS_CSV = "detections.csv"
FLOW_CSV = "flow.csv"
LOG_FILE = "log.txt"

CONF_THRES = 0.35
LINE_A_Y = 0.55
LINE_B_Y = 0.75

def log(msg: str):
    print(msg)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def open_source(primary: str, fallback: str):
    cap = cv2.VideoCapture(primary)
    if cap.isOpened():
        log(f"[INFO] Source opened: {primary}")
        return cap, primary, False
    log(f"[WARN] Primary source unavailable ({primary}); switching to MP4 備援: {fallback}")
    cap_fb = cv2.VideoCapture(fallback)
    return cap_fb, fallback, True

def main():
    Path(LOG_FILE).unlink(missing_ok=True)
    model = YOLO(WEIGHTS)
    names = model.names
    log(f"[INFO] Loaded {WEIGHTS} with classes: {names}")

    cap, active_src, used_fallback = open_source(PRIMARY_SOURCE, FALLBACK_SOURCE)
    if not cap.isOpened():
        log("[ERROR] Failed to open both primary and fallback MP4 sources.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    y_a = int(h * LINE_A_Y)
    y_b = int(h * LINE_B_Y)

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )

    seen_a = set()
    seen_b = set()
    prev_cy = {}
    flow_counts = {"A_to_B": 0, "B_to_A": 0}

    frame_idx = 0
    det_rows = []

    results = model.track(
        source=active_src,
        tracker="bytetrack.yaml",
        stream=True,
        conf=CONF_THRES,
        verbose=False,
    )

    for r in results:
        frame_idx += 1
        frame = r.orig_img.copy()

        cv2.line(frame, (0, y_a), (w, y_a), (0, 255, 255), 2)
        cv2.putText(frame, "LINE A", (12, y_a - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.line(frame, (0, y_b), (w, y_b), (255, 200, 0), 2)
        cv2.putText(frame, "LINE B", (12, y_b - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

        if r.boxes is not None and r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.int().cpu().tolist()
            clss = r.boxes.cls.int().cpu().tolist()
            confs = r.boxes.conf.cpu().numpy()

            for (x1, y1, x2, y2), tid, cid, cf in zip(boxes, ids, clss, confs):
                label = names.get(cid, str(cid))
                cy = (y1 + y2) / 2.0

                if tid in prev_cy:
                    py = prev_cy[tid]
                    if py < y_a <= cy and tid not in seen_a:
                        seen_a.add(tid)
                        flow_counts["A_to_B"] += 1
                    elif py > y_b >= cy and tid not in seen_b:
                        seen_b.add(tid)
                        flow_counts["B_to_A"] += 1
                prev_cy[tid] = cy

                det_rows.append([frame_idx, tid, label, round(float(cf), 3), int(x1), int(y1), int(x2), int(y2), int(used_fallback)])
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(frame, f"ID:{tid} {label} {cf:.2f}", (int(x1), max(20, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        cv2.putText(frame, f"A->B: {flow_counts['A_to_B']}  B->A: {flow_counts['B_to_A']}  Fallback: {used_fallback}",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        writer.write(frame)

    writer.release()

    with open(DETECTIONS_CSV, "w", newline="", encoding="utf-8") as f:
        w_csv = csv.writer(f)
        w_csv.writerow(["frame", "track_id", "class", "conf", "x1", "y1", "x2", "y2", "fallback_used"])
        w_csv.writerows(det_rows)

    with open(FLOW_CSV, "w", newline="", encoding="utf-8") as f:
        w_csv = csv.writer(f)
        w_csv.writerow(["direction", "unique_track_count"])
        w_csv.writerow(["A_to_B", flow_counts["A_to_B"]])
        w_csv.writerow(["B_to_A", flow_counts["B_to_A"]])
        w_csv.writerow(["total_crossed", flow_counts["A_to_B"] + flow_counts["B_to_A"]])

    log(f"[DONE] Frames: {frame_idx} | A->B: {flow_counts['A_to_B']} | B->A: {flow_counts['B_to_A']} | Detections: {len(det_rows)}")

if __name__ == "__main__":
    main()
