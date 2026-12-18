import cv2

cap = cv2.VideoCapture("traffic_demo.mp4")
step = max(1, round(cap.get(cv2.CAP_PROP_FPS) or 30))
idx = saved = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    if idx % step == 0:
        saved += 1
        cv2.imwrite(f"frames/frame_{saved:04d}.jpg", frame)
    idx += 1

cap.release()
print("Saved:", saved)
