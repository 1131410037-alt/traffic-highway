# Highway Traffic Detection & Tracking Submission

Computer vision pipeline for highway traffic detection, object tracking, and flow counting, prepared for submission with model weights hosted externally via GitHub Releases.

## Repository & Release Links
- **Repository:** https://github.com/1131410037-alt/traffic-highway
- **Model Weights Release (`v1_best-5`):** https://github.com/1131410037-alt/traffic-highway/releases/tag/v1_best-5

## Model Weights
- **Checkpoint:** `best.pt` (~6.18 MB / 6,483,754 bytes)
- **Hosting:** Attached to GitHub Release `v1_best-5` (excluded from Git via `*.pt` in `.gitignore`)
- **Placement:** Download `best.pt` from the release page and place it in the project root (`./best.pt`) before running inference scripts.

## Project Structure
- `extract.py` — Frame/data extraction script
- `track_count.py` — Vehicle tracking and traffic flow counting script
- `detections.csv` — Detection output records
- `flow.csv` — Aggregated traffic flow metrics
- `log.txt` — Execution and processing log
- `.gitignore` — Excludes virtual environments, build/run artifacts, videos, and weight files (`*.pt`, `*.onnx`, `*.engine`)
- `README.md` — Project documentation

## Setup & Usage
1. Clone the repository:
   ```bash
   git clone [https://github.com/1131410037-alt/traffic-highway.git](https://github.com/1131410037-alt/traffic-highway.git)
   cd traffic-highway
