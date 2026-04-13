# SAM3 Agent 点提示分割功能

## 概述

为 SAM3 Agent 添加了新的 `segment_by_point` 工具，允许 MLLM 通过精确的点坐标进行对象分割。这是对原有 `segment_phrase` (文本提示分割) 的重要补充。

## 新增文件

### 核心实现
- `sam3/agent/client_sam3_point.py` - 点提示分割服务实现
  - `sam3_inference_with_points()` - 基于点坐标的 SAM3 推理
  - `call_sam_point_service()` - 点分割服务调用接口

### 测试和演示
- `test_point_segmentation.py` - 基础功能测试
- `mytools/demo/Agent_point_seg.py` - 完整的 Agent 使用示例

## 修改文件

### 1. `sam3/agent/agent_core.py`
- 添加 `segment_by_point` 工具处理逻辑
- 更新 `agent_inference()` 函数签名，添加 `sam3_processor` 参数
- 添加点坐标验证和错误处理

### 2. `sam3/agent/system_prompts/system_prompt.txt`
- 添加 `segment_by_point` 工具完整说明
- 包含使用场景、参数格式、10条重要规则

## 工具对比

| 特性 | segment_phrase | segment_by_point |
|------|----------------|------------------|
| 输入 | 文本描述 | 点坐标 |
| 适用场景 | 有明确名称的物体 | 位置明确但难描述 |
| 精确度 | 中等 | 高 |
| 速度 | 快 | 更快 |
| 示例输入 | "tiger" | [[0.5, 0.5]] |

## 使用方法

### 方法 1: 直接调用点分割服务

```python
from sam3.agent.client_sam3_point import call_sam_point_service
from sam3.model.sam3_image_processor import Sam3Processor

# 初始化 processor
processor = Sam3Processor(model, confidence_threshold=0.5)

# 调用点分割
output_path = call_sam_point_service(
    sam3_processor=processor,
    image_path="path/to/image.jpg",
    point_coords=[[0.5, 0.5], [0.7, 0.3]],  # 归一化坐标
    point_labels=[1, 1],  # 1=前景, 0=背景
    output_folder_path="output/"
)
```

### 方法 2: 在 Agent 中使用

```python
from sam3.agent.agent_inference import agent_inference

messages, outputs, image = agent_inference(
    img_path="path/to/image.jpg",
    initial_text_prompt="可能受地质灾害影响的建筑物",
    sam3_processor=processor,  # 必须传入
    max_generations=20
)
```

MLLM 会自动决定何时使用 `segment_by_point`:

```json
{
  "name": "segment_by_point",
  "parameters": {
    "point_coords": [[0.3, 0.4], [0.7, 0.6]],
    "point_labels": [1, 1]
  }
}
```

## 工具参数说明

### point_coords (必需)
- 类型: `array of [x, y]`
- 格式: `[[x1, y1], [x2, y2], ...]`
- 范围: 每个坐标必须在 [0, 1]
- 坐标系: (0, 0) = 左上角, (1, 1) = 右下角

### point_labels (可选)
- 类型: `array of integers`
- 值: `1` = 前景点, `0` = 背景点
- 默认: 所有点都是前景 (全为 1)

## 工作流程示例

```
用户查询: "可能受地质灾害影响的建筑物"
    ↓
Round 1: MLLM 分析图像
    → MLLM 思考: "我看到图像中间有两栋疑似受损的建筑"
    → 估计位置: 左侧建筑 ~(0.3, 0.4), 右侧建筑 ~(0.7, 0.6)
    ↓
Round 2: segment_by_point([[0.3, 0.4], [0.7, 0.6]])
    → SAM3 基于点提示生成 mask
    → 返回带编号的 mask 可视化
    ↓
Round 3: MLLM 验证结果
    → select_masks_and_return([1, 2])
    ↓
完成
```

## 坐标估算指南

MLLM 应该这样思考坐标:

```
图像布局:
┌─────────────┐
│ (0,0) → 1.0 │
│   ↓         │
│  1.0        │
└─────────────┘

示例:
- 图像中心: [0.5, 0.5]
- 左上角的物体: [0.25, 0.25]
- 右下角的物体: [0.75, 0.75]
- 水平中间, 上方: [0.5, 0.3]
```

## 技术实现细节

### 点到 Box 的转换

由于 SAM3 原生接口使用的是 `add_geometric_prompt` (box),我们将点转换为小的 box:

```python
delta = 0.02  # 2% of image size
box = [x_norm, y_norm, delta, delta]  # [center_x, center_y, width, height]
```

### 优势
1. **利用现有接口**: 无需修改 SAM3 核心代码
2. **保持一致性**: 使用统一的 geometric_prompt 机制
3. **精确控制**: Delta 值可调节以适应不同场景

## 测试

### 运行基础测试
```bash
cd g:/s/all_code/deeplearning/sam3
python test_point_segmentation.py
```

### 运行完整 Agent 演示
```bash
python mytools/demo/Agent_point_seg.py
```

## 注意事项

1. **坐标归一化**: 所有坐标必须在 [0, 1] 范围内
2. **Processor 传递**: 使用 Agent 时必须传入 `sam3_processor` 参数
3. **Mask 删除**: 与 `segment_phrase` 一样,每次调用会删除之前的 mask
4. **精度权衡**: 坐标不需要完全精确, SAM3 有一定的容错性

## 未来改进

- [ ] 支持原生点提示 (如果 SAM3 添加该接口)
- [ ] 自动优化 delta 值
- [ ] 支持负点 (背景点) 更精细的控制
- [ ] 添加可视化调试工具显示点位置

## 作者

实现于 2026-02-05
