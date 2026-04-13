import json
import os
import glob
from pathlib import Path
import numpy as np
from PIL import Image

def labelme_to_coco(labelme_json_dir, image_dir, output_json_path):
    """
    将 LabelMe 格式的 JSON 转换为 COCO 格式。
    """
    categories = []
    category_map = {}
    images = []
    annotations = []
    
    ann_id = 1
    img_id = 1
    
    json_files = glob.glob(os.path.join(labelme_json_dir, "*.json"))
    
    for json_file in json_files:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        file_name = data.get("imagePath")
        height = data.get("imageHeight")
        width = data.get("imageWidth")
        
        # 如果 JSON 里没有宽高，尝试读取图片
        if height is None or width is None:
            img_path = os.path.join(image_dir, file_name)
            if os.path.exists(img_path):
                with Image.open(img_path) as img:
                    width, height = img.size
            else:
                print(f"警告: 无法获取图片尺寸且图片不存在: {img_path}")
                continue

        images.append({
            "id": img_id,
            "file_name": file_name,
            "height": height,
            "width": width
        })
        
        for shape in data["shapes"]:
            label = shape["label"]
            if label not in category_map:
                new_id = len(categories) + 1
                category_map[label] = new_id
                categories.append({
                    "id": new_id,
                    "name": label,
                    "supercategory": "none"
                })
            
            cat_id = category_map[label]
            points = shape["points"]
            
            # 计算 bbox: [x_min, y_min, width, height]
            pts = np.array(points)
            x_min = float(np.min(pts[:, 0]))
            y_min = float(np.min(pts[:, 1]))
            x_max = float(np.max(pts[:, 0]))
            y_max = float(np.max(pts[:, 1]))
            w = x_max - x_min
            h = y_max - y_min
            
            # 计算面积 (简单近似，对多边形可以使用 shoelace formula)
            # 这里为了 SAM3 训练，精确面积不是最关键但应尽量准
            area = 0.5 * np.abs(np.dot(pts[:,0], np.roll(pts[:,1], 1)) - np.dot(pts[:,1], np.roll(pts[:,0], 1)))
            
            # 格式化 segmentation [[x1, y1, x2, y2, ...]]
            segmentation = [pts.flatten().tolist()]
            
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "segmentation": segmentation,
                "area": area,
                "bbox": [x_min, y_min, w, h],
                "iscrowd": 0
            })
            ann_id += 1
            
        img_id += 1

    coco_data = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }
    
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, ensure_ascii=False, indent=2)
    
    print(f"成功转换 {len(json_files)} 个文件，结果已保存至: {output_json_path}")
    print(f"类别映射: {category_map}")

if __name__ == "__main__":
    labelme_dir = r"f:\all_code\deeplearning\sam3\mydata\hk_sample\json"
    image_dir = r"f:\all_code\deeplearning\sam3\mydata\hk_sample\JPEGImages"
    output_path = r"f:\all_code\deeplearning\sam3\mydata\hk_sample\sam3\train_annotations.json"
    
    labelme_to_coco(labelme_dir, image_dir, output_path)
