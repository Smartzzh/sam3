#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SAM3 Agent 完整测试脚本
展示如何使用不同的 LLM 后端运行 SAM3 Agent
"""

import os
import sys
import torch
from functools import partial
from pathlib import Path

# 添加项目根目录到路径
SAM3_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(SAM3_ROOT))

# ============================================================================
# 第一步: 配置 PyTorch 环境
# ============================================================================
print("🔧 配置 PyTorch 环境...")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
torch.inference_mode().__enter__()

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


# ============================================================================
# 第二步: 加载 SAM3 模型
# ============================================================================
print("🚀 加载 SAM3 模型...")
import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

sam3_root = os.path.dirname(sam3.__file__)
bpe_path = f"{sam3_root}/assets/bpe_simple_vocab_16e6.txt.gz"

# 修改为你的模型路径
checkpoint_path = r"C:\Users\Microsoft-JZJ\Desktop\sam3.pt"

sam3_model = build_sam3_image_model(bpe_path=bpe_path, checkpoint_path=checkpoint_path)
processor = Sam3Processor(sam3_model, confidence_threshold=0.5)
print("✅ SAM3 模型加载完成")


# ============================================================================
# 第三步: 配置 LLM 后端
# ============================================================================
print("\n🤖 配置 LLM 后端...")

# 选择你要使用的配置
USE_CONFIG = "qwen"  # 可选: "qwen", "gpt4o", "local_vllm"

LLM_CONFIGS = {
    # 阿里云通义千问
    "qwen": {
        "provider": "vllm",
        "name": "qwen3-vl-plus",
        "model": "qwen3-vl-plus",
        "api_key": "sk-6973c8afd7e74474bc666e48f16c2e03",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    },
    
    # OpenAI GPT-4o (通过中转 API)
    "gpt4o": {
        "provider": "vllm",
        "name": "gpt-4o",
        "model": "gpt-4o",
        "api_key": "sk-lJDo6qHZbBgP3Cc8pHZpPkcmPxDQd57J7bfB8UdK7nPGPjyd",
        "base_url": "https://api.chatanywhere.org/v1",
    },
    
    # 本地 vLLM 服务器
    "local_vllm": {
        "provider": "vllm",
        "name": "Qwen/Qwen3-VL-8B-Thinking",
        "model": "Qwen/Qwen3-VL-8B-Thinking",
        "api_key": "DUMMY_API_KEY",
        "base_url": "http://0.0.0.0:8001/v1",
    },
}

llm_config = LLM_CONFIGS[USE_CONFIG]
print(f"✅ 使用 LLM: {llm_config['model']}")
print(f"   API 地址: {llm_config['base_url']}")


# ============================================================================
# 第四步: 准备 Agent 推理函数
# ============================================================================
from sam3.agent.client_llm import send_generate_request as send_generate_request_orig
from sam3.agent.client_sam3 import call_sam_service as call_sam_service_orig
from sam3.agent.inference import run_single_image_inference

# 使用 partial 绑定配置参数
send_generate_request = partial(
    send_generate_request_orig,
    server_url=llm_config["base_url"],
    model=llm_config["model"],
    api_key=llm_config["api_key"]
)

call_sam_service = partial(
    call_sam_service_orig,
    sam3_processor=processor
)


# ============================================================================
# 第五步: 运行测试用例
# ============================================================================
print("\n" + "=" * 80)
print("开始 SAM3 Agent 测试")
print("=" * 80 + "\n")

# 测试用例列表
test_cases = [
    {
        "image": r"G:\s\all_code\deeplearning\sam3\assets\images\test_image.jpg",
        "prompt": "the leftmost child wearing blue vest",
        "description": "复杂查询: 找到穿蓝色背心的最左边的孩子"
    },
    {
        "image": r"G:\s\all_code\deeplearning\sam3\assets\images\test_image.jpg",
        "prompt": "the girl with glasses",
        "description": "简单查询: 找到戴眼镜的女孩"
    },
    {
        "image": r"G:\s\all_code\deeplearning\sam3\assets\images\test_image.jpg",
        "prompt": "all children",
        "description": "多目标查询: 找到所有孩子"
    },
]

# 选择要运行的测试用例 (0, 1, 2 或 [0, 1, 2] 运行全部)
SELECTED_TESTS = [0]  # 只运行第一个测试

output_dir = str(SAM3_ROOT / "agent_output")
os.makedirs(output_dir, exist_ok=True)

for idx in SELECTED_TESTS:
    test_case = test_cases[idx]
    
    print(f"\n{'=' * 80}")
    print(f"测试用例 {idx + 1}: {test_case['description']}")
    print(f"{'=' * 80}")
    print(f"📷 图像: {test_case['image']}")
    print(f"💬 查询: {test_case['prompt']}")
    print()
    
    try:
        output_image_path = run_single_image_inference(
            image_path=test_case["image"],
            text_prompt=test_case["prompt"],
            llm_config=llm_config,
            send_generate_request=send_generate_request,
            call_sam_service=call_sam_service,
            debug=True,
            output_dir=output_dir
        )
        
        if output_image_path:
            print(f"\n✅ 测试用例 {idx + 1} 完成!")
            print(f"📊 结果保存在: {output_image_path}")
        
    except Exception as e:
        print(f"\n❌ 测试用例 {idx + 1} 失败!")
        print(f"错误信息: {e}")
        import traceback
        traceback.print_exc()


# ============================================================================
# 第六步: 显示结果 (可选)
# ============================================================================
print("\n" + "=" * 80)
print("所有测试完成!")
print("=" * 80)
print(f"\n📁 输出目录: {output_dir}")
print("\n可用文件:")
print("  - *_pred.json: 预测结果 (掩码、边界框、置信度)")
print("  - *_pred.png: 可视化图像")
print("  - *_history.json: 完整对话历史")

# 在 Jupyter notebook 中可以使用以下代码显示图像:
# from IPython.display import display, Image
# if output_image_path:
#     display(Image(filename=output_image_path))
