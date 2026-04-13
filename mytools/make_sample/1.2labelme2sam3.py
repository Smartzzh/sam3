import cv2
import numpy as np
from pathlib import Path
import json
def imread_chinese(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imread_mask(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)

def generate_prompts_from_mask(mask):
    prompts = []

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]

        if area < 100:  # 过滤噪声
            continue

        # bbox
        bbox = [int(x), int(y), int(x + w), int(y + h)]

        # 正点（随机取目标内一点）
        ys, xs = np.where(labels == i)
        idx = np.random.choice(len(xs))
        pos_point = [int(xs[idx]), int(ys[idx]), 1]

        # 负点（随机背景）
        bg_ys, bg_xs = np.where(mask == 0)
        if len(bg_xs) > 0:
            idx = np.random.choice(len(bg_xs))
            neg_point = [int(bg_xs[idx]), int(bg_ys[idx]), 0]
        else:
            neg_point = None

        prompts.append({
            "bbox": bbox,
            "points": [pos_point] + ([neg_point] if neg_point else [])
        })

    return prompts


def convert_mask2sam3(image_dir, mask_dir, output_dir):
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)
    output_dir = Path(output_dir)

    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "masks").mkdir(parents=True, exist_ok=True)
    (output_dir / "prompts").mkdir(parents=True, exist_ok=True)

    for mask_path in mask_dir.glob('*'):
        name = mask_path.stem

        # 找对应图片（支持jpg/png）
        image_path = None
        for ext in ['.jpg', '.png', '.tif']:
            p = image_dir / (name + ext)
            if p.exists():
                image_path = p
                break

        if image_path is None:
            print(f"找不到图片: {name}")
            continue

        img = imread_chinese(str(image_path))
        mask = imread_mask(str(mask_path))

        if img is None or mask is None:
            print(f"读取失败: {name}")
            continue

        # 二值化（保险）
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # === 生成prompt ===
        prompts = generate_prompts_from_mask(mask)

        # === 保存 ===
        cv2.imwrite(str(output_dir / "images" / image_path.name), img)
        cv2.imwrite(str(output_dir / "masks" / f"{name}.png"), mask)

        with open(output_dir / "prompts" / f"{name}.json", 'w', encoding='utf-8') as f:
            json.dump(prompts, f, indent=2)

        print(f"完成: {name} -> {len(prompts)} 个实例")


if __name__ == "__main__":
    image_dir = r"F:\all_code\deeplearning\mmsegmentation\mydata\香港样本\JPEGImages"
    mask_dir = r"F:\all_code\deeplearning\mmsegmentation\mydata\香港样本\SegmentationClass255"
    output_dir = r"F:\all_code\deeplearning\mmsegmentation\mydata\香港样本\SegmentationClass255"

    convert_mask2sam3(image_dir, mask_dir, output_dir)