"""
测试点提示分割功能的示例脚本
"""
import sys
sys.path.append('g:/s/all_code/deeplearning/sam3')

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.agent.client_sam3_point import call_sam_point_service

# 构建模型
sam3_root = "g:/s/all_code/deeplearning/sam3"
bpe_path = f"{sam3_root}/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
checkpoint_path = r"C:\Users\Microsoft-JZJ\Desktop\sam3.pt"

print("Loading SAM3 model...")
model = build_sam3_image_model(bpe_path=bpe_path, checkpoint_path=checkpoint_path)
processor = Sam3Processor(model, confidence_threshold=0.5)

# 测试图像
image_path = "g:/s/all_code/deeplearning/sam3/assets/images/test_image.jpg"

# 测试点提示分割
print("\nTesting point-based segmentation...")
print("Using point at center of image: [[0.5, 0.5]]")

# 调用点提示服务
output_json_path = call_sam_point_service(
    sam3_processor=processor,
    image_path=image_path,
    point_coords=[[0.5, 0.5]],  # 图像中心点
    point_labels=None,  # 默认为前景
    output_folder_path="sam3_agent_out/test_point_seg"
)

print(f"\nResults saved to: {output_json_path}")
print("\n✅ Point-based segmentation test completed!")

# 测试多点分割
print("\n\nTesting multi-point segmentation...")
print("Using multiple points: [[0.3, 0.3], [0.7, 0.7]]")

output_json_path_multi = call_sam_point_service(
    sam3_processor=processor,
    image_path=image_path,
    point_coords=[[0.3, 0.3], [0.7, 0.7]],
    point_labels=[1, 1],  # 都是前景点
    output_folder_path="sam3_agent_out/test_point_seg"
)

print(f"\nResults saved to: {output_json_path_multi}")
print("\n✅ Multi-point segmentation test completed!")
