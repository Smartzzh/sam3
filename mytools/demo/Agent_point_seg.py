"""
SAM3 Agent 点提示分割完整示例

这个脚本展示了如何使用新添加的 segment_by_point 工具
通过 MLLM 识别位置并使用点提示进行精确分割
"""
import sys
sys.path.append('g:/s/all_code/deeplearning/sam3')

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.agent.agent_core import agent_inference
from sam3.agent.client_llm import send_generate_request
from sam3.agent.client_sam3 import call_sam_service

# ==================== 配置部分 ====================

# 模型路径
SAM3_ROOT = "g:/s/all_code/deeplearning/sam3"
BPE_PATH = f"{SAM3_ROOT}/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
CHECKPOINT_PATH = r"C:\Users\Microsoft-JZJ\Desktop\sam3.pt"
LLM_CONFIG = {
    'provider': 'vllm',
    'name': 'qwen3-vl-plus',
    'model': 'qwen3-vl-plus',
    'api_key': 'sk-6973c8afd7e74474bc666e48f16c2e03',
    'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1'
}
# LLM 配置 (使用你的API)
# LLM_CONFIG = {
#     "provider": "vllm",
#     "name": "gpt-4o"
#     "model": "gpt-4o",
#     "api_key": "sk-lJDo6qHZbBgP3Cc8pHZpPkcmPxDQd57J7bfB8UdK7nPGPjyd",
#     "base_url": "https://api.chatanywhere.org/v1"
# }

# 测试图像和查询
IMAGE_PATH = "g:/s/all_code/deeplearning/sam3/assets/images/ScreenShot_2026-02-05_113621_794.png"
TEXT_QUERY = "可能受地质灾害影响的建筑物"

# ==================== 主程序 ====================

def main():
    print("=" * 80)
    print("SAM3 Agent - 点提示分割功能演示")
    print("=" * 80)
    
    # 1. 加载 SAM3 模型
    print("\n[1/3] 加载 SAM3 模型...")
    model = build_sam3_image_model(bpe_path=BPE_PATH, checkpoint_path=CHECKPOINT_PATH)
    processor = Sam3Processor(model, confidence_threshold=0.5)
    print("✅ SAM3 模型加载完成")
    
    # 2. 配置 LLM 客户端
    print("\n[2/3] 配置 MLLM 客户端...")
    print(f"   - 模型: {LLM_CONFIG['model']}")
    print(f"   - API: {LLM_CONFIG['base_url']}")
    print("✅ MLLM 配置完成")
    
    # 3. 运行 Agent 推理
    print("\n[3/3] 运行 Agent 推理...")
    print(f"   - 图像: {IMAGE_PATH}")
    print(f"   - 查询: {TEXT_QUERY}")
    print("\n" + "-" * 80)
    
    try:
        messages, final_outputs, rendered_image = agent_inference(
            img_path=IMAGE_PATH,
            initial_text_prompt=TEXT_QUERY,
            sam3_processor=processor,  # 传入 processor
            debug=False,
            max_generations=20,
            output_dir="sam3_agent_out/point_demo"
        )
        
        print("\n" + "=" * 80)
        print("✅ Agent 推理完成!")
        print("=" * 80)
        
        print(f"\n📊 结果统计:")
        print(f"   - 检测到的对象数量: {len(final_outputs['pred_boxes'])}")
        print(f"   - 总轮数: {len([m for m in messages if m['role'] == 'assistant'])}")
        print(f"   - 输出文件: sam3_agent_out/point_demo/")
        
        # 显示使用了哪些工具
        print(f"\n🔧 使用的工具:")
        for msg in messages:
            if msg['role'] == 'assistant' and 'content' in msg:
                for content in msg['content']:
                    if isinstance(content, dict) and content.get('type') == 'text':
                        text = content['text']
                        if '<tool>' in text:
                            tool_name = text.split('"name": "')[1].split('"')[0] if '"name"' in text else "unknown"
                            print(f"   ✓ {tool_name}")
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
    
# ==================== 使用说明 ====================
"""
这个脚本展示了 SAM3 Agent 的新功能：

1. **segment_by_point** 工具:
   - MLLM 可以分析图像并识别目标物体的位置
   - 提供归一化的点坐标 [[x, y], ...] (范围 0-1)
   - SAM3 基于这些点生成精确的分割mask

2. **工作流程**:
   Round 1: MLLM 分析图像，识别目标位置
   Round 2: 调用 segment_by_point([[0.3, 0.4], [0.6, 0.7]])
   Round 3: MLLM 验证并选择最终mask

3. **优势**:
   - 比文本提示更精确
   - 避免歧义
   - 可以处理难以用文字描述的目标

4. **与 segment_phrase 的对比**:
   - segment_phrase: 适合有明确名称的物体
   - segment_by_point: 适合位置明确但难以描述的目标
"""
