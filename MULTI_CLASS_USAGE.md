# 多类别识别使用指南

## 功能概述

该脚本现在支持同时识别多个类别，可以：
- 同时处理多个prompt（用逗号分隔）
- 为每个类别生成单独的输出文件
- 或生成多波段GeoTIFF（每个波段代表一个类别）
- 在shapefile中为不同类别添加类别标签

## 使用方法

### 1. 单个类别（原有功能）

```bash
python predict_geo.py \
    --folder "I:/数据/临时" \
    --checkpoint "C:/Users/Microsoft-JZJ/Desktop/sam3.pt" \
    --output-dir "output" \
    --prompt "building" \
    --to-shp
```

输出：
- `image_mask.tif` - 单波段GeoTIFF
- `image_mask.shp` - shapefile（包含class='building'）

### 2. 多个类别 - 分别保存（默认）

```bash
python predict_geo.py \
    --folder "I:/数据/临时" \
    --checkpoint "C:/Users/Microsoft-JZJ/Desktop/sam3.pt" \
    --output-dir "output" \
    --prompt "building,road,tree" \
    --to-shp
```

输出（为每个类别生成独立文件）：
- `image_mask_building.tif` + `image_mask_building.shp`
- `image_mask_road.tif` + `image_mask_road.shp`
- `image_mask_tree.tif` + `image_mask_tree.shp`

### 3. 多个类别 - 多波段GeoTIFF

```bash
python predict_geo.py \
    --folder "I:/数据/临时" \
    --checkpoint "C:/Users/Microsoft-JZJ/Desktop/sam3.pt" \
    --output-dir "output" \
    --prompt "building,road,tree" \
    --multiband \
    --to-shp
```

输出：
- `image_mask.tif` - 多波段GeoTIFF
  - Band 1: building
  - Band 2: road
  - Band 3: tree
- `image_mask.shp` - 合并的shapefile（class属性区分各类别）

### 4. 多个类别 - 合并单波段（不同像素值）

```bash
python predict_geo.py \
    --folder "I:/数据/临时" \
    --checkpoint "C:/Users/Microsoft-JZJ/Desktop/sam3.pt" \
    --output-dir "output" \
    --prompt "building,road,tree" \
    --merge-classes \
    --to-shp
```

输出：
- `image_mask.tif` - 单波段GeoTIFF
  - 像素值 0: 背景
  - 像素值 1: building
  - 像素值 2: road
  - 像素值 3: tree
- `image_mask.shp` - 合并的shapefile（class属性区分各类别）

## 参数说明

| 参数 | 说明 | 示例 |
|------|------|------|
| `--prompt` | 用逗号分隔的类别列表 | `"building,road,tree"` |
| `--multiband` | 将所有类别保存在一个多波段文件中 | 添加此参数启用 |
| `--merge-classes` | 将所有类别合并为一个单波段文件（不同像素值） | 添加此参数启用 |
| `--to-shp` | 转换为shapefile | 添加此参数启用 |
| `--folder` | 输入文件夹（递归搜索） | `"I:/数据/临时"` |
| `--output-dir` | 输出文件夹 | `"output"` |

## 完整示例

### 批量处理多个类别

```bash
python predict_geo.py \
    --folder "I:/数据/临时" \
    --checkpoint "C:/Users/Microsoft-JZJ/Desktop/sam3.pt" \
    --output-dir "C:/Users/Microsoft-JZJ/Desktop/output" \
    --prompt "building,road,vegetation,water" \
    --window-size 1024 \
    --stride 1024 \
    --device cuda \
    --to-shp
```

这将：
1. ✅ 递归搜索文件夹中所有影像（.img, .tif, .png）
2. ✅ 为每张影像识别4个类别
3. ✅ 生成12个文件（每张影像4个TIF + 4个SHP）
4. ✅ 保持子文件夹结构

### 使用多波段模式

```bash
python predict_geo.py \
    --folder "I:/数据/临时" \
    --checkpoint "C:/Users/Microsoft-JZJ/Desktop/sam3.pt" \
    --output-dir "C:/Users/Microsoft-JZJ/Desktop/output" \
    --prompt "building,road,vegetation,water" \
    --multiband \
    --window-size 1024 \
    --stride 1024 \
    --device cuda \
    --to-shp
```

这将：
1. ✅ 递归搜索文件夹中所有影像
2. ✅ 为每张影像识别4个类别
3. ✅ 生成2个文件（每张影像1个多波段TIF + 1个合并SHP）
4. ✅ shapefile的class属性标识每个多边形的类别

## 输出文件说明

### GeoTIFF文件

**单类别 / 多类别分别保存：**
- 单波段，值为0（背景）或255（该类别）

**多波段模式：**
- 多个波段，每个波段代表一个类别
- 每个波段的描述包含类别名称
- 可在QGIS中查看波段描述

**合并单波段模式 (--merge-classes)：**
- 单波段，像素值代表类别索引（1, 2, 3...）
- 0代表背景
- 后面的类别会覆盖前面的类别（如果有重叠）

### Shapefile文件

所有shapefile都包含以下属性：
- `id`: 多边形ID（整数）
- `class`: 类别名称（字符串）

**分别保存模式：**
- 每个shapefile只包含一个类别的多边形

**多波段模式（合并shapefile）：**
- 一个shapefile包含所有类别的多边形
- 通过`class`属性区分不同类别

## 建议的类别prompt

根据您的需求选择合适的prompt：

### 城市环境
```
"building,road,vegetation,water,parking_lot,playground"
```

### 自然环境
```
"forest,grassland,water,bare_soil,rock"
```

### 灾害评估
```
"building,damaged_building,debris,road,landslide"
```

### 农业
```
"cropland,orchard,greenhouse,irrigation,farmhouse"
```

## 性能提示

1. **处理速度**：识别N个类别需要N倍的推理时间
2. **内存使用**：多类别会增加内存使用（每个类别一个mask）
3. **建议**：
   - 先用单个类别测试，确保prompt有效
   - 批量处理时选择合适的window-size和stride
   - GPU内存不足时减小window-size

## 常见问题

**Q: 可以识别多少个类别？**
A: 理论上无限制，但每增加一个类别，处理时间成倍增加。建议一次不超过5-6个类别。

**Q: 多波段模式和分别保存哪个更好？**
A: 
- 多波段：文件更少，便于管理，适合需要同时查看多个类别
- 分别保存：每个类别独立，便于单独处理和分析

**Q: shapefile中的class属性可以修改吗？**
A: 可以，在GIS软件中可以编辑属性表。

**Q: 如何查看多波段GeoTIFF的波段描述？**
A: 使用QGIS打开文件，在图层属性中可以看到每个波段的描述。
