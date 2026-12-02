import cv2
from pathlib import Path

Path("outputs").mkdir(exist_ok=True)

# 1. อ่านภาพจากไฟล์ (ค่าเริ่มต้นเป็นภาพสี BGR 3 ช่องสัญญาณ)
img = cv2.imread("assets/sample.jpg")
if img is None:
    raise FileNotFoundError("ไม่พบไฟล์ assets/sample.jpg")


print(img[0,0,0]) 

"""
# 2. ตรวจสอบคุณสมบัติโครงสร้างข้อมูลภาพ
height, width, channels = img.shape
print(f"ความกว้าง (Width)  : {width} px")
print(f"ความสูง (Height)   : {height} px")
print(f"จำนวนช่องสี        : {channels}")
print(f"ชนิดข้อมูล (dtype) : {img.dtype}")  # ปกติคือ uint8 (0 - 255)

# 3. อ่านค่าสีที่พิกเซลกึ่งกลางภาพ (พิกัดอ้างอิงคือ [y, x])
cy, cx = height // 2, width // 2
b, g, r = img[cy, cx]
print(f"ค่าสีที่จุดกึ่งกลาง ({cx}, {cy}) -> B={b}, G={g}, R={r}")

# 4. แสดงภาพและบันทึกเป็นไฟล์ใหม่
cv2.imshow("Module 1 - Original Image", img)
cv2.imwrite("outputs/m1_saved.png", img)

cv2.waitKey(0)
cv2.destroyAllWindows()

"""