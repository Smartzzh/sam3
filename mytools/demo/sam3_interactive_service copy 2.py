from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import torch
import numpy as np
import PIL.Image
import io
import base64
import os
import sys

# SAM3 导入
try:
    import sam3
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
except ImportError:
    print("SAM3 not installed. Please install from https://github.com/facebookresearch/sam3")
    sys.exit(1)

app = Flask(__name__)
CORS(app)

# 全局变量
processor = None
current_state = None
current_image = None

# 配置
SAM3_CHECKPOINT = r"C:\Users\Microsoft-JZJ\Desktop\sam3.pt"
BPE_PATH = None  # 将自动从 SAM3 包中获取

def initialize_sam3():
    """初始化SAM3模型"""
    global processor, BPE_PATH
    
    if processor is not None:
        return True
    
    try:
        # 设置PyTorch优化
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        torch.inference_mode().__enter__()
        
        # 获取BPE路径
        sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
        BPE_PATH = f"{sam3_root}/assets/bpe_simple_vocab_16e6.txt.gz"
        
        # 加载模型
        print(f"Loading SAM3 model from {SAM3_CHECKPOINT}...")
        model = build_sam3_image_model(
            bpe_path=BPE_PATH,
            checkpoint_path=SAM3_CHECKPOINT,
            device="cuda"
        )
        
        processor = Sam3Processor(model)
        print("SAM3 model loaded successfully!")
        return True
        
    except Exception as e:
        print(f"Error initializing SAM3: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


@app.route('/api/sam3/init-image', methods=['POST'])
def init_image():
    """初始化影像，设置SAM3处理器"""
    global current_state, current_image, processor
    
    if not initialize_sam3():
        return jsonify({'status': 'error', 'msg': 'SAM3模型初始化失败'}), 500
    
    try:
        # 获取影像数据
        data = request.get_json()
        
        if 'image_url' in data:
            # 从URL加载影像
            image_path = data['image_url']
            
            # 处理前端相对路径
            if image_path.startswith('/dataset') or image_path.startswith('/'):
                # 假设前端public目录
                frontend_root = r"H:\all_code\vue\landslide\public"
                # 移除开头的/ (如果是相对于root)
                rel_path = image_path.lstrip('/')
                possible_path = os.path.join(frontend_root, rel_path)
                if os.path.exists(possible_path):
                    image_path = possible_path
            
            if not os.path.exists(image_path):
                return jsonify({'status': 'error', 'msg': f'影像文件不存在: {image_path}'}), 400
            image = PIL.Image.open(image_path).convert('RGB')
            
        elif 'image_base64' in data:
            # 从Base64加载影像
            image_data = base64.b64decode(data['image_base64'])
            image = PIL.Image.open(io.BytesIO(image_data)).convert('RGB')
        else:
            return jsonify({'status': 'error', 'msg': '未提供影像数据'}), 400
        
        # 设置影像
        current_image = image
        current_state = processor.set_image(image)
        
        return jsonify({
            'status': 'ok',
            'width': image.size[0],
            'height': image.size[1],
            'msg': '影像初始化成功'
        })
        
    except Exception as e:
        import traceback
        return jsonify({
            'status': 'error',
            'msg': f'初始化失败: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/sam3/segment-text', methods=['POST'])
def segment_text():
    """使用文本提示进行分割"""
    global current_state, processor
    
    if current_state is None:
        return jsonify({'status': 'error', 'msg': '请先初始化影像'}), 400
    
    try:
        data = request.get_json()
        prompt = data.get('prompt', '').strip()
        
        if not prompt:
            return jsonify({'status': 'error', 'msg': '文本提示不能为空'}), 400
        
        # 执行分割
        current_state = processor.set_text_prompt(prompt, current_state)
        
        # 提取结果
        masks = current_state.get('masks', [])
        boxes = current_state.get('boxes', [])
        scores = current_state.get('scores', [])
        
        # 转换为可序列化格式
        results = []
        for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
            mask_np = mask[0].cpu().numpy()
            box_np = box.cpu().numpy().tolist()
            score_val = float(score)
            
            # 将mask转换为PNG base64
            mask_binary = (mask_np > 0.5).astype(np.uint8) * 255
            mask_img = PIL.Image.fromarray(mask_binary, mode='L')
            buffered = io.BytesIO()
            mask_img.save(buffered, format='PNG')
            mask_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            results.append({
                'id': i,
                'mask': mask_base64,
                'box': box_np,
                'score': score_val
            })
        
        return jsonify({
            'status': 'ok',
            'results': results,
            'count': len(results),
            'msg': f'检测到 {len(results)} 个目标'
        })
        
    except Exception as e:
        import traceback
        return jsonify({
            'status': 'error',
            'msg': f'分割失败: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/sam3/segment-box', methods=['POST'])
def segment_box():
    """使用框选提示进行分割"""
    global current_state, processor
    
    if current_state is None:
        return jsonify({'status': 'error', 'msg': '请先初始化影像'}), 400
    
    try:
        data = request.get_json()
        box_data = data.get('box')  # [center_x, center_y, width, height] normalized
        is_positive = data.get('is_positive', True)
        
        if not box_data or len(box_data) != 4:
            return jsonify({'status': 'error', 'msg': '框选数据格式错误'}), 400
        
        # 执行分割
        current_state = processor.add_geometric_prompt(box_data, is_positive, current_state)
        
        # 提取结果
        masks = current_state.get('masks', [])
        boxes = current_state.get('boxes', [])
        scores = current_state.get('scores', [])
        
        # 转换为可序列化格式
        results = []
        for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
            mask_np = mask[0].cpu().numpy()
            box_np = box.cpu().numpy().tolist()
            score_val = float(score)
            
            # 将mask转换为PNG base64
            mask_binary = (mask_np > 0.5).astype(np.uint8) * 255
            mask_img = PIL.Image.fromarray(mask_binary, mode='L')
            buffered = io.BytesIO()
            mask_img.save(buffered, format='PNG')
            mask_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            results.append({
                'id': i,
                'mask': mask_base64,
                'box': box_np,
                'score': score_val
            })
        
        return jsonify({
            'status': 'ok',
            'results': results,
            'count': len(results),
            'msg': f'检测到 {len(results)} 个目标'
        })
        
    except Exception as e:
        import traceback
        return jsonify({
            'status': 'error',
            'msg': f'分割失败: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/sam3/segment-point', methods=['POST'])
def segment_point():
    """使用点击提示进行分割"""
    global current_state, processor
    
    if current_state is None:
        return jsonify({'status': 'error', 'msg': '请先初始化影像'}), 400
    
    try:
        data = request.get_json()
        points = data.get('points', [])  # [[x, y, is_positive], ...]
        
        if not points:
            return jsonify({'status': 'error', 'msg': '点击数据为空'}), 400
        
        # SAM3可能需要特殊的点击处理，这里简化处理
        # 根据SAM3实际API调整
        for point in points:
            x, y, is_positive = point
            # 将点转换为小框
            img_h = current_state['original_height']
            img_w = current_state['original_width']
            
            # 归一化坐标
            norm_x = x / img_w
            norm_y = y / img_h
            
            # 创建一个小框 (5% 宽度和高度)
            box = [norm_x, norm_y, 0.05, 0.05]
            current_state = processor.add_geometric_prompt(box, is_positive, current_state)
        
        # 提取结果
        masks = current_state.get('masks', [])
        boxes = current_state.get('boxes', [])
        scores = current_state.get('scores', [])
        
        # 转换为可序列化格式
        results = []
        for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
            mask_np = mask[0].cpu().numpy()
            box_np = box.cpu().numpy().tolist()
            score_val = float(score)
            
            # 将mask转换为PNG base64
            mask_binary = (mask_np > 0.5).astype(np.uint8) * 255
            mask_img = PIL.Image.fromarray(mask_binary, mode='L')
            buffered = io.BytesIO()
            mask_img.save(buffered, format='PNG')
            mask_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            results.append({
                'id': i,
                'mask': mask_base64,
                'box': box_np,
                'score': score_val
            })
        
        return jsonify({
            'status': 'ok',
            'results': results,
            'count': len(results),
            'msg': f'检测到 {len(results)} 个目标'
        })
        
    except Exception as e:
        import traceback
        return jsonify({
            'status': 'error',
            'msg': f'分割失败: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/sam3/clear-prompts', methods=['POST'])
def clear_prompts():
    """清除所有提示"""
    global current_state, processor
    
    if current_state is None:
        return jsonify({'status': 'error', 'msg': '请先初始化影像'}), 400
    
    try:
        current_state = processor.reset_all_prompts(current_state)
        
        if 'prompted_boxes' in current_state:
            del current_state['prompted_boxes']
        
        return jsonify({
            'status': 'ok',
            'msg': '已清除所有提示'
        })
        
    except Exception as e:
        import traceback
        return jsonify({
            'status': 'error',
            'msg': f'清除失败: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/sam3/set-confidence', methods=['POST'])
def set_confidence():
    """设置置信度阈值"""
    global current_state, processor
    
    if current_state is None:
        return jsonify({'status': 'error', 'msg': '请先初始化影像'}), 400
    
    try:
        data = request.get_json()
        confidence = data.get('confidence', 0.5)
        
        current_state = processor.set_confidence_threshold(confidence, current_state)
        
        return jsonify({
            'status': 'ok',
            'confidence': confidence,
            'msg': f'置信度阈值设置为 {confidence}'
        })
        
    except Exception as e:
        import traceback
        return jsonify({
            'status': 'error',
            'msg': f'设置失败: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/sam3/health', methods=['GET'])
def health_check():
    """健康检查"""
    global processor
    
    return jsonify({
        'status': 'ok',
        'sam3_initialized': processor is not None,
        'has_current_image': current_state is not None
    })


if __name__ == '__main__':
    print("Starting SAM3 Interactive Service...")
    print(f"SAM3 Checkpoint: {SAM3_CHECKPOINT}")
    
    # 预初始化模型（可选）
    # initialize_sam3()
    
    app.run(host='0.0.0.0', port=5001, debug=False)
