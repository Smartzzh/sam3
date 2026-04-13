import torch
from PIL import Image
import matplotlib.pyplot as plt
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# 加载 SAM3 模型
model = build_sam3_image_model(checkpoint_path=r"C:\Users\Microsoft-JZJ\Desktop\sam3.pt")
processor = Sam3Processor(model)

# 加载图像
image = Image.open(r"G:\s\all_code\deeplearning\sam3\assets\images\泸定局部.png")
inference_state = processor.set_image(image)

# 这里就是魔法时刻了！用文本描述你想要的东西
text_prompt = "Buildings in remote sensing imagery"  # 你可以随便输入任意概念
output = processor.set_text_prompt(state=inference_state, prompt=text_prompt)

# 获取分割结果
masks = output["masks"]        # 分割掩码
boxes = output["boxes"]        # 边界框
scores = output["scores"]      # 置信度得分

# 显示结果
def show_results(image, masks, boxes, scores, text_prompt):
    fig, axes = plt.subplots(1, len(masks) + 1, figsize=(15, 5))
    
    # 显示原图
    axes[0].imshow(image)
    axes[0].set_title("原图")
    axes[0].axis('off')
    
    # 显示各个分割结果
    for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
        axes[i+1].imshow(image)
        axes[i+1].imshow(mask, alpha=0.6, cmap='viridis')
        
        # 绘制边界框
        x1, y1, x2, y2 = box
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                           fill=False, color='red', linewidth=2)
        axes[i+1].add_patch(rect)
        
        axes[i+1].set_title(f"得分: {score:.3f}")
        axes[i+1].axis('off')
    
    plt.suptitle(f'文本提示: "{text_prompt}"', fontsize=16)
    plt.tight_layout()
    plt.show()

show_results(image, masks, boxes, scores, text_prompt)