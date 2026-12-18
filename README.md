# traffic-highway — YOLOv8 + ByteTrack Vehicle Detection & Counting

Local vehicle detection, ByteTrack multi-object tracking, A/B line-crossing deduplication, and MP4 fallback (`備援`) pipeline tested on Windows with Python 3.12.

## Deliverables
- `track_count.py` — Tracking, A/B line counting, CSV/MP4 export, and fallback logger
- `output.mp4` — Annotated output video (575 frames)
- `detections.csv` — Per-frame bounding boxes, `track_id`, `class`, `conf`, and `fallback_used`
- `flow.csv` — Deduplicated crossing counts (`A_to_B`, `B_to_A`, `total_crossed`)
- `log.txt` — Runtime and fallback status log

## Results Summary
| Metric | Value | Notes |
| :--- | :--- | :--- |
| Roboflow Validation (RF-DETR) | 90.0% mAP50 | 20 frames (`car` 92.0%, `truck` 94.0%, `bus` 83.0%) |
| Local Tracking Smoke Test | 575 frames / 67 unique IDs | COCO `yolov8n.pt` + ByteTrack |
| Total Detections | 3,315 | `car`: 3,057, `truck`: 173, `bus`: 48, `train`: 37 (false positive) |
| Flow Counts (`flow.csv`) | `A->B: 0`, `B->A: 18`, `total: 18` | Deduplicated by `track_id` |
| Fallback Test (T4) | Passed | Switched from `missing_stream.mp4` to `traffic_demo.mp4` (`fallback_used=1`) |

## Known Limitations & Next Upgrade
- **COCO baseline noise:** `yolov8n.pt` produced 37 `train` detections; filter `cid in {2, 5, 7}` or swap in a custom `best.pt` trained from the Roboflow `v1` YOLOv8 export (`car`, `truck`, `bus`).
- **Small dataset caveat:** The 20-frame Roboflow set is a sanity check; pair it with manual counts (`N` vs. `M`) and an unseen CCTV clip for final grading.
- **Log encoding:** Write `log.txt` with ASCII (`MP4 fallback`) or `utf-8-sig` to avoid mojibake in Windows editors.
