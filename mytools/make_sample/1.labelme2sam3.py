import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
 
def convert_labelme_to_sam3(json_dir, image_dir, output_base_dir):
    '''
    将LabelMe标注的JSON文件批量转换为SAM3训练格式。
    参数:
        json_dir: 存放所有.json文件的目录
        image_dir: 存放所有原始图片的目录
        output_base_dir: 输出根目录，下面会自动创建images/, masks/, prompts/
    '''
    output_base = Path(output_base_dir)
    (output_base / "images").mkdir(parents=True, exist_ok=True)
    (output_base / "masks").mkdir(parents=True, exist_ok=True)
    (output_base / "prompts").mkdir(parents=True, exist_ok=True)
 
    for json_file in Path(json_dir).glob('*.json'):
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
 
        image_path = Path(image_dir) / data['imagePath']
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"警告: 无法读取图片 {image_path}，跳过{json_file.name}")
            continue
        height, width = img.shape[:2]
 
        # 初始化一个全零掩码
        mask = np.zeros((height, width), dtype=np.uint8)
 
        all_prompts = []
        for shape in data['shapes']:
            label = shape['label'].strip().lower() # 统一转为小写，去除空格
            # 简单的翻译或同义词处理，例如将'缺陷'转为'defect'
            # 这里可以扩展你的词典
            prompt_dict = {'滑坡': 'landslide'}
            prompt = prompt_dict.get(label, label) # 如果是英文则保持原样
 
            points = np.array(shape['points'], dtype=np.int32)
            # 使用cv2.fillPoly填充多边形，值设为255
            cv2.fillPoly(mask, [points], 255)
            all_prompts.append(prompt)
 
        # 保存掩码
        mask_filename = json_file.stem + '_mask.png'
        cv2.imwrite(str(output_base / "masks" / mask_filename), mask)
 
        # 复制图像（或可在此处做统一resize）
        image_output_path = output_base / "images" / data['imagePath']
        cv2.imwrite(str(image_output_path), img)
 
        # 生成提示文本文件。如果一张图有多个目标，用分号连接。
        prompt_text = '; '.join(all_prompts)
        prompt_filename = json_file.stem + '.txt'
        with open(output_base / "prompts" / prompt_filename, 'w', encoding='utf-8') as f:
            f.write(prompt_text)
 
        print(f"已处理: {json_file.name} -> 提示: {prompt_text}")
    

if __name__ == "__main__":
    json_dir = r"F:\all_code\deeplearning\sam3\mydata\hk_sample\json"
    image_dir = r"F:\all_code\deeplearning\sam3\mydata\hk_sample\JPEGImages"
    output_base_dir = r"F:\all_code\deeplearning\sam3\mydata\hk_sample\sam3"
    convert_labelme_to_sam3(json_dir, image_dir, output_base_dir)
