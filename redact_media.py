import os
import sys
import shutil
import subprocess
import cv2
import numpy as np
import imageio_ffmpeg
from rapidocr import RapidOCR

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}


def init_engine():
    return RapidOCR(params={
        "Global.use_det": True,
        "Global.use_cls": False,
        "Global.use_rec": False,
    })


def redact_frame(engine, frame, pad_px: int = 4):
    result = engine(frame)
    if result.boxes is None:
        return frame

    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for box in result.boxes:
        pts = np.array(box, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

    if pad_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (pad_px * 2 + 1, pad_px * 2 + 1))
        mask = cv2.dilate(mask, kernel, iterations=1)

    frame[mask == 255] = (0, 0, 0)
    return frame


def process_image(engine, input_path: str, output_path: str):
    img_data = np.fromfile(input_path, dtype=np.uint8)
    img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[錯誤] 無法讀取圖片：{input_path}")
        return

    masked_img = redact_frame(engine, img)
    ext = os.path.splitext(output_path)[1]
    success, encoded = cv2.imencode(ext, masked_img)
    if success:
        encoded.tofile(output_path)
        print(f"[完成] 圖片已儲存：{output_path}")


def process_video(engine, input_path: str, output_path: str):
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

        masked_frame = redact_frame(engine, frame)
        out.write(masked_frame)

        frame_idx += 1
        if frame_idx % 30 == 0 or frame_idx == total_frames:
            print(f"\r處理進度：{frame_idx}/{total_frames} 幀 ({frame_idx / max(total_frames, 1) * 100:.1f}%)", end="")

    cap.release()
    out.release()
    print("\n正在合併原始音軌...")

    # 使用內建的 ffmpeg 將原始音軌合併回無聲影片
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
    if len(sys.argv) < 2:
        print("請將圖片或影片拖曳到此執行檔上即可自動處理。")
        input("按 Enter 鍵離開...")
        sys.exit(0)

    print("正在載入離線偵測模型...")
    engine = init_engine()

    for path in sys.argv[1:]:
        if not os.path.isfile(path):
            continue

        base, ext = os.path.splitext(path)
        ext_lower = ext.lower()

        if ext_lower in IMAGE_EXTS:
            process_image(engine, path, f"{base}_masked{ext}")
        elif ext_lower in VIDEO_EXTS:
            process_video(engine, path, f"{base}_masked.mp4")
        else:
            print(f"[略過] 不支援的格式：{path}")

    print("\n所有檔案處理完畢！")
    input("按 Enter 鍵離開...")

