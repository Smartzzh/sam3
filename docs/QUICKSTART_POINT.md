# 快速开始: SAM3 点提示分割

## 5分钟上手

### 1. 最简单的例子

```python
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.agent.client_sam3_point import call_sam_point_service

# 加载模型
model = build_sam3_image_model(
    bpe_path="sam3/assets/bpe_simple_vocab_16e6.txt.gz",
    checkpoint_path="path/to/sam3.pt"
)
processor = Sam3Processor(model)

# 分割图像中心的物体
call_sam_point_service(
    sam3_processor=processor,
    image_path="image.jpg",
    point_coords=[[0.5, 0.5]],  # 中心点
)
```

### 2. 分割多个物体

```python
# 分割图像中的三个物体
call_sam_point_service(
    sam3_processor=processor,
    image_path="image.jpg",
    point_coords=[
        [0.3, 0.3],  # 左上
        [0.7, 0.3],  # 右上
        [0.5, 0.7],  # 下方
    ],
)
```

### 3. 使用前景/背景点

```python
# 前景点 + 背景点 (更精确)
call_sam_point_service(
    sam3_processor=processor,
    image_path="image.jpg",
    point_coords=[
        [0.5, 0.5],  # 目标物体中心
        [0.1, 0.1],  # 背景区域
    ],
    point_labels=[1, 0],  # 1=前景, 0=背景
)
```

### 4. 与 Agent 配合使用

```python
from sam3.agent.agent_core import agent_inference

# Agent 会自动决定何时使用点提示
messages, outputs, image = agent_inference(
    img_path="image.jpg",
    initial_text_prompt="Find the damaged buildings",
    sam3_processor=processor,
)
```

## 坐标估算技巧

### 将图像分为 3×3 网格

```
┌─────┬─────┬─────┐
│ 0.16│ 0.5 │ 0.83│  ← y = 0.16
├─────┼─────┼─────┤
│     │  ●  │     │  ← y = 0.5 (中间)
├─────┼─────┼─────┤
│     │     │     │  ← y = 0.83
└─────┴─────┴─────┘
  ↑     ↑     ↑
 0.16  0.5  0.83
 
中心: [0.5, 0.5]
左上: [0.16, 0.16]
右下: [0.83, 0.83]
```

### 常用位置参考

```python
# 中心
center = [0.5, 0.5]

# 四个角
top_left = [0.2, 0.2]
top_right = [0.8, 0.2]
bottom_left = [0.2, 0.8]
bottom_right = [0.8, 0.8]

# 边缘中点
top_center = [0.5, 0.2]
bottom_center = [0.5, 0.8]
left_center = [0.2, 0.5]
right_center = [0.8, 0.5]
```

## 常见问题

### Q: 坐标不精确怎么办?
A: SAM3 有很好的容错性,只要大致在物体上即可。

### Q: 如何选择使用点提示还是文本提示?
A: 
- **用点提示**: 位置明确,难以用文字描述
- **用文本提示**: 有明确名称,位置不确定

### Q: 可以混合使用吗?
A: 目前不行。每次调用会清除之前的 mask。但可以先用一个工具,然后根据结果选择另一个工具。

## 下一步

- 查看完整文档: `docs/POINT_SEGMENTATION.md`
- 运行测试: `python test_point_segmentation.py`
- Agent 演示: `python mytools/demo/Agent_point_seg.py`
