import cv2
import time
from datetime import datetime
from pathlib import Path

CAPTURE_DIR = Path("outputs/captures")
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("ไม่สามารถเชื่อมต่อเว็บแคมได้")

# ตั้งค่าความละเอียดกล้อง (ขึ้นอยู่กับฮาร์ดแวร์กล้องที่รองรับ)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

mode = "normal"  # normal, gray, edge
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # คำนวณ FPS แบบเรียลไทม์
    curr_time = time.time()
    fps = 1.0 / max(curr_time - prev_time, 1e-6)
    prev_time = curr_time

    # เลือกโหมดการแสดงผล
    if mode == "gray":
        display = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
    elif mode == "edge":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        display = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    else:
        display = frame.copy()

    # แสดงข้อมูลสถานะบนหน้าจอ
    h = display.shape[0]
    cv2.putText(display, f"Mode: {mode.upper()} | FPS: {fps:.1f}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(display, "[s] Snap | [n] Normal [g] Gray [e] Edge | [q] Quit",
                (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.imshow("Module 4 - Webcam Studio", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        file_path = CAPTURE_DIR / f"img_{ts}.jpg"
        cv2.imwrite(str(file_path), frame)  # บันทึกภาพต้นฉบับที่ไม่มีตัวอักษรทับ
        print(f"ถ่ายภาพสำเร็จ: {file_path}")
    elif key == ord("n"):
        mode = "normal"
    elif key == ord("g"):
        mode = "gray"
    elif key == ord("e"):
        mode = "edge"
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()