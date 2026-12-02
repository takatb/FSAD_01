import csv
import cv2
import time
from datetime import datetime
from pathlib import Path

# ตั้งค่าคลาสที่ต้องการเก็บข้อมูล (กดปุ่มตัวเลข 1 หรือ 2 เพื่อสลับคลาส)
CLASSES = {
    "1": "good",
    "2": "defect",
}
DATASET_ROOT = Path("dataset")
META_FILE = DATASET_ROOT / "metadata.csv"

ROI_SIZE = 300          # ขนาดกรอบ ROI (300x300 px)
SAVE_SIZE = (224, 224)  # ขนาดภาพมาตรฐานสำหรับจัดเก็บ
AUTO_INTERVAL = 0.5     # ระยะห่างการถ่ายภาพอัตโนมัติ (วินาที)

# เตรียมโฟลเดอร์แยกตามคลาสและไฟล์ metadata.csv
for cls_name in CLASSES.values():
    (DATASET_ROOT / cls_name).mkdir(parents=True, exist_ok=True)

if not META_FILE.exists():
    with open(META_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label", "timestamp", "width", "height"])


def save_sample(roi_bgr, label: str) -> Path:
    """ปรับขนาด บันทึกภาพ ROI และเขียนข้อมูลลง metadata.csv"""
    resized = cv2.resize(roi_bgr, SAVE_SIZE, interpolation=cv2.INTER_AREA)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{label}_{ts}.jpg"
    save_path = DATASET_ROOT / label / filename
    cv2.imwrite(str(save_path), resized)

    with open(META_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([filename, label, ts, SAVE_SIZE[0], SAVE_SIZE[1]])
    return save_path


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("ไม่สามารถเชื่อมต่อเว็บแคมได้")

    active_label = CLASSES["1"]
    auto_mode = False
    last_capture_time = 0.0

    # นับจำนวนภาพที่มีอยู่เดิมในแต่ละคลาส
    counts = {cls: len(list((DATASET_ROOT / cls).glob("*.jpg"))) for cls in CLASSES.values()}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        x1, y1 = (w - ROI_SIZE) // 2, (h - ROI_SIZE) // 2
        x2, y2 = x1 + ROI_SIZE, y1 + ROI_SIZE

        # คัดลอก ROI สะอาดก่อนวาด UI ทับลงบนเฟรมแสดงผล
        roi_clean = frame[y1:y2, x1:x2].copy()

        # ระบบถ่ายภาพอัตโนมัติเมื่อเปิดโหมด Auto
        now = time.time()
        if auto_mode and (now - last_capture_time >= AUTO_INTERVAL):
            save_sample(roi_clean, active_label)
            counts[active_label] += 1
            last_capture_time = now

        # วาดกรอบและแถบสถานะ
        box_color = (0, 200, 0) if active_label == "good" else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        auto_text = "ON" if auto_mode else "OFF"
        summary = " | ".join(f"{k}: {v}" for k, v in counts.items())

        cv2.putText(frame, f"Class: {active_label.upper()} | Auto: {auto_text}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, box_color, 2)
        cv2.putText(frame, f"Total -> {summary}",
                    (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
        cv2.putText(frame, "[1] good [2] defect | [s] Save | [a] Auto | [q] Quit",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        cv2.imshow("Module 5 - Dataset Collector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("1"):
            active_label = CLASSES["1"]
        elif key == ord("2"):
            active_label = CLASSES["2"]
        elif key == ord("s"):
            path = save_sample(roi_clean, active_label)
            counts[active_label] += 1
            print(f"บันทึกแล้ว: {path}")
        elif key == ord("a"):
            auto_mode = not auto_mode
            last_capture_time = now
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()