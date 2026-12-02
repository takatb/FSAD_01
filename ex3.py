import cv2
from pathlib import Path

VIDEO_PATH = "assets/sample.mp4"
OUT_VIDEO = "outputs/m3_processed.mp4"
Path("outputs").mkdir(exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"ไม่สามารถเปิดไฟล์วิดีโอได้: {VIDEO_PATH}")

# อ่านข้อมูล Metadata ของวิดีโอ
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"วิดีโอ: {width}x{height} | {fps:.1f} FPS | จำนวน {total_frames} เฟรม")

# เตรียมตัวบันทึกวิดีโอผลลัพธ์
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (width, height))

frame_idx = 0
paused = False
delay_ms = max(1, int(1000 / fps))

while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break  # สิ้นสุดไฟล์วิดีโอ

        frame_idx += 1

        # ตัวอย่างการประมวลผล: แปลงภาพเป็น Grayscale แล้วคืนกลับเป็น 3 ช่องสีเพื่อบันทึกเป็น MP4
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        cv2.putText(processed, f"Frame: {frame_idx}/{total_frames}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        writer.write(processed)
        cv2.imshow("Module 3 - Video Player [Space: Pause | q: Quit]", processed)

    key = cv2.waitKey(delay_ms) & 0xFF
    if key == ord(" "):
        paused = not paused
    elif key == ord("q"):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()
print(f"บันทึกวิดีโอผลลัพธ์เรียบร้อยที่: {OUT_VIDEO}")