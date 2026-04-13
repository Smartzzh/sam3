import requests
import base64
from PIL import Image
import io
import os

BASE_URL = "http://192.168.100.103:5001"

IMAGE_PATH = r"G:\s\all_code\deeplearning\sam3\assets\images\泸定局部.png"   # ← 改成你的测试影像
SAVE_DIR = "results"
os.makedirs(SAVE_DIR, exist_ok=True)


def health_check():
    resp = requests.get(f"{BASE_URL}/api/sam3/health")
    print("Health:", resp.json())


def init_image_by_path():
    resp = requests.post(
        f"{BASE_URL}/api/sam3/init-image",
        json={
            "image_url": IMAGE_PATH
        }
    )
    print("Init image:", resp.json())


def init_image_by_base64():
    with open(IMAGE_PATH, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode("utf-8")

    resp = requests.post(
        f"{BASE_URL}/api/sam3/init-image",
        json={
            "image_base64": img_base64
        }
    )
    print("Init image (base64):", resp.json())


def segment_by_text(prompt="building"):
    resp = requests.post(
        f"{BASE_URL}/api/sam3/segment-text",
        json={
            "prompt": prompt
        }
    )

    data = resp.json()
    print("Segment text:", data["msg"])

    for item in data.get("results", []):
        mask_b64 = item["mask"]
        mask_bytes = base64.b64decode(mask_b64)
        mask_img = Image.open(io.BytesIO(mask_bytes))
        mask_img.save(os.path.join(SAVE_DIR, f"mask_{item['id']}.png"))


if __name__ == "__main__":
    health_check()

    # 二选一即可
    init_image_by_path()
    # init_image_by_base64()

    segment_by_text("building")  # ← 文本提示
