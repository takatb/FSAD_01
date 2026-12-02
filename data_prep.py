import argparse
from pathlib import Path
import cv2
from huggingface_hub import snapshot_download

VALID_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]


def download_category(category: str, dataset_dir: Path) -> Path:
    """ดาวน์โหลด MVTec AD เฉพาะหมวดหมู่ที่กำหนด"""
    if category not in VALID_CATEGORIES:
        raise ValueError(f"ไม่พบหมวดหมู่ '{category}' กรุณาเลือกจาก: {VALID_CATEGORIES}")

    print(f"กำลังดาวน์โหลดหมวดหมู่ '{category}' ไปยัง {dataset_dir} ...")
    snapshot_download(
        repo_id="foersben/mvtec-ad",
        repo_type="dataset",
        allow_patterns=[f"{category}/**"],
        local_dir=str(dataset_dir),
    )
    return dataset_dir / category


def summarize_dataset(cat_dir: Path) -> None:
    """สรุปจำนวนภาพในชุด train และ test"""
    train_good = list((cat_dir / "train" / "good").glob("*.png"))
    print(f"\nสรุปข้อมูลหมวดหมู่: {cat_dir.name}")
    print(f"  - train/good: {len(train_good)} ภาพ")

    test_dir = cat_dir / "test"
    if test_dir.exists():
        for sub in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            count = len(list(sub.glob("*.png")))
            print(f"  - test/{sub.name}: {count} ภาพ")


def build_workshop_assets(cat_dir: Path, assets_dir: Path) -> None:
    """สร้างภาพตัวอย่างและวิดีโอจำลองสำหรับใช้ในแบบฝึกหัด Ex 1 - Ex 3"""
    assets_dir.mkdir(parents=True, exist_ok=True)
    good_imgs = sorted((cat_dir / "train" / "good").glob("*.png"))
    if not good_imgs:
        return

    # 1. สร้างไฟล์ assets/sample.jpg สำหรับ Ex 1 และ Ex 2
    sample_img = cv2.imread(str(good_imgs[0]))
    cv2.imwrite(str(assets_dir / "sample.jpg"), sample_img)

    # 2. สร้างวิดีโอ assets/sample.mp4 สำหรับ Ex 3 (รวมภาพปกติและภาพมีตำหนิ)
    defect_imgs = []
    for sub in sorted((cat_dir / "test").iterdir()):
        if sub.is_dir() and sub.name != "good":
            defect_imgs.extend(sorted(sub.glob("*.png"))[:5])

    selected_imgs = good_imgs[:15] + defect_imgs[:10]
    video_size = (640, 640)
    fps = 15.0
    hold_frames = 10  # แสดงแต่ละภาพค้างไว้ 10 เฟรม

    writer = cv2.VideoWriter(
        str(assets_dir / "sample.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        video_size,
    )
    for img_path in selected_imgs:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        frame = cv2.resize(img, video_size, interpolation=cv2.INTER_AREA)
        for _ in range(hold_frames):
            writer.write(frame)
    writer.release()

    print(f"\nสร้างไฟล์สำหรับเวิร์กชอปเรียบร้อย:")
    print(f"  - {assets_dir / 'sample.jpg'}")
    print(f"  - {assets_dir / 'sample.mp4'}")


def main():
    parser = argparse.ArgumentParser(description="ดาวน์โหลด MVTec AD เฉพาะหมวดหมู่")
    parser.add_argument(
        "--category",
        type=str,
        default="metal_nut",
        choices=VALID_CATEGORIES,
        help="ชื่อหมวดหมู่ชิ้นงาน (ค่าเริ่มต้น: metal_nut)",
    )
    parser.add_argument("--out", type=str, default="dataset", help="โฟลเดอร์ปลายทาง")
    args = parser.parse_args()

    cat_dir = download_category(args.category, Path(args.out))
    summarize_dataset(cat_dir)
    build_workshop_assets(cat_dir, Path("assets"))


if __name__ == "__main__":
    main()