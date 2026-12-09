import os
import sys
import json
import shutil
import subprocess
import cv2
import numpy as np
import imageio_ffmpeg
from rapidocr import RapidOCR

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}

# 內建安全預設值（即使缺少 config.json 或欄位遺失也不會報錯）
DEFAULT_CONFIG = {
    "box_type": "poly",          # "poly" 貼合曲線多邊形 / "quad" 傳統四邊形
    "unclip_ratio": 1.6,         # 偵測框擴張比例（預設 1.6，圓弧字沒包滿可調高至 1.8~2.0）
    "box_thresh": 0.5,           # 文字偵測靈敏度（0.1~0.9，越低抓得越寬鬆）
    "pad_px": 4,                 # 塗黑遮罩額外往外擴張的像素數
    "exclude_zones": [
        # 預設正中央 10% 區域不塗黑（寬 45%~55%、高 45%~55%，支援任意多頂點多邊形）
        [
            [0.45, 0.45],
            [0.55, 0.45],
            [0.55, 0.55],
            [0.45, 0.55]
        ]
    ]
}


def get_app_dir():
    """取得執行檔或腳本所在的資料夾路徑（相容 PyInstaller 打包後環境）"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def load_config():
    """讀取同目錄下的 config.json，若不存在或格式錯誤則自動使用預設值"""
    config = DEFAULT_CONFIG.copy()
    config_path = os.path.join(get_app_dir(), "config.json")

    if not os.path.exists(config_path):
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=4, ensure_ascii=False)
            print(f"[提示] 找不到 config.json，已自動建立預設設定檔：{config_path}")
        except Exception:
            pass  # 若資料夾無寫入權限（例如唯讀光碟），仍直接用記憶體預設值執行
        return config

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            user_config = json.load(f)
        if isinstance(user_config, dict):
            # 逐項合併，確保使用者刪掉某個欄位時仍會補上預設值
            config.update(user_config)
    except Exception as e:
        print(f"[警告] config.json 格式有誤，將使用內建預設設定：{e}")

    return config


def init_engine(config: dict):
    return RapidOCR(params={
        "Global.use_det": True,
        "Global.use_cls": False,
        "Global.use_rec": False,
        "Det.box_type": config.get("box_type", "poly"),
        "Det.unclip_ratio": float(config.get("unclip_ratio", 1.6)),
        "Det.box_thresh": float(config.get("box_thresh", 0.5)),
    })


def redact_frame(engine, frame, config: dict):
    result = engine(frame)
    if result.boxes is None:
        return frame

    h, w = frame.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for box in result.boxes:
        pts = np.array(box, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

    pad_px = int(config.get("pad_px", 4))
    if pad_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (pad_px * 2 + 1, pad_px * 2 + 1))
        mask = cv2.dilate(mask, kernel, iterations=1)

    # 將指定的「多邊形排除區域」在遮罩上挖空（設為 0，不塗黑）
    exclude_zones = config.get("exclude_zones", [])
    if isinstance(exclude_zones, list):
        for zone in exclude_zones:
            if isinstance(zone, list) and len(zone) >= 3:
                pts = np.array([
                    [int(w * max(0.0, min(1.0, pt[0]))), int(h * max(0.0, min(1.0, pt[1])))]
                    for pt in zone if isinstance(pt, list) and len(pt) == 2
                ], dtype=np.int32)
                if len(pts) >= 3:
                    cv2.fillPoly(mask, [pts], 0)

    frame[mask == 255] = (0, 0, 0)
    return frame


def process_image(engine, input_path: str, output_path: str, config: dict):
    img_data = np.fromfile(input_path, dtype=np.uint8)
    img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[錯誤] 無法讀取圖片：{input_path}")
        return

    masked_img = redact_frame(engine, img, config)
    ext = os.path.splitext(output_path)[1]
    success, encoded = cv2.imencode(ext, masked_img)
    if success:
        encoded.tofile(output_path)
        print(f"[完成] 圖片已儲存：{output_path}")


def process_video(engine, input_path: str, output_path: str, config: dict):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[錯誤] 無法開啟影片：{input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    temp_video = output_path + ".temp.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        masked_frame = redact_frame(engine, frame, config)
        out.write(masked_frame)

        frame_idx += 1
        if frame_idx % 30 == 0 or frame_idx == total_frames:
            print(f"\r處理進度：{frame_idx}/{total_frames} 幀 ({frame_idx / max(total_frames, 1) * 100:.1f}%)", end="")

    cap.release()
    out.release()
    print("\n正在合併原始音軌...")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-i", temp_video,
        "-i", input_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        output_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if os.path.exists(output_path):
        os.remove(temp_video)
    else:
        shutil.move(temp_video, output_path)

    print(f"[完成] 影片已儲存：{output_path}")


if __name__ == "__main__":
    config = load_config()

    if len(sys.argv) < 2:
        print("請將圖片或影片拖曳到此執行檔上即可自動處理。")
        print(f"目前偵測模式：{config.get('box_type')} | 排除區域數量：{len(config.get('exclude_zones', []))}")
        input("按 Enter 鍵離開...")
        sys.exit(0)

    print(f"正在載入離線偵測模型（模式：{config.get('box_type')}）...")
    engine = init_engine(config)

    for path in sys.argv[1:]:
        if not os.path.isfile(path):
            continue

        base, ext = os.path.splitext(path)
        ext_lower = ext.lower()

        if ext_lower in IMAGE_EXTS:
            process_image(engine, path, f"{base}_masked{ext}", config)
        elif ext_lower in VIDEO_EXTS:
            process_video(engine, path, f"{base}_masked.mp4", config)
        else:
            print(f"[略過] 不支援的格式：{path}")

    print("\n所有檔案處理完畢！")
    input("按 Enter 鍵離開...")

