import cv2
import numpy as np

img = cv2.imread("assets/sample.jpg")
if img is None:
    raise FileNotFoundError("ไม่พบไฟล์ assets/sample.jpg")

# 1. การแปลงระบบสี (Color Space Conversion)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)    # สำหรับแสดงผลใน Matplotlib หรือส่งเข้า PyTorch
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # สำหรับการประมวลผลความเข้มแสง
img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)    # สำหรับคัดแยกสีวัตถุที่ทนต่อแสงเงา

# 2. การปรับขนาดและตัดพื้นที่สนใจ (Resize & ROI Crop)
img_resized = cv2.resize(img, (320, 320), interpolation=cv2.INTER_AREA)
roi = img_resized[60:260, 60:260]  # ตัดกรอบ 200x200 ตรงกลางภาพ [y1:y2, x1:x2]

# 3. การแปลงทางเรขาคณิต (พื้นฐาน Data Augmentation)
img_flip_h = cv2.flip(img_resized, 1)  # พลิกภาพแนวนอน (ซ้าย-ขวา)
img_rot90 = cv2.rotate(img_resized, cv2.ROTATE_90_CLOCKWISE)

# 4. การลดสัญญาณรบกวน การแบ่งแยกวัตถุ และการหาขอบ (Filtering & Edge)
blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
_, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
edges = cv2.Canny(blurred, threshold1=50, threshold2=150)

# 5. การทำ Normalization (แปลงช่วง 0-255 เป็น 0.0-1.0 ชนิด float32 สำหรับ AI)
img_normalized = img_rgb.astype(np.float32) / 255.0
print(f"ช่วงค่าหลัง Normalization: min={img_normalized.min():.2f}, max={img_normalized.max():.2f}")

# แสดงผลเปรียบเทียบ
cv2.imshow("Resized", img_resized)
cv2.imshow("ROI Crop", roi)
cv2.imshow("Otsu Binary", binary)
cv2.imshow("Canny Edges", edges)

cv2.waitKey(0)
cv2.destroyAllWindows()