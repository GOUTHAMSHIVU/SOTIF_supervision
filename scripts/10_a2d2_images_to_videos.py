"""Create one MP4 per immediate subfolder of image sequences.
Example:
  py a2d2_images_to_videos.py --input "D:\\A2D2\\front_center" --output "D:\\A2D2\\review_videos" --fps 5
This creates review videos; it does not prove images are continuous video frames.
"""
import argparse
import csv
import re
from pathlib import Path
import cv2
import os
import sys

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def natural_key(path):
    return [int(x) if x.isdigit() else x.lower()
            for x in re.split(r"(\\d+)", str(path))]

def images_in(folder, recursive=True):
    paths = folder.rglob("*") if recursive else folder.iterdir()
    return sorted([p for p in paths if p.is_file() and p.suffix.lower() in EXTS],
                  key=natural_key)

def fit_frame(frame, width, height):
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    frame = cv2.resize(frame, (nw, nh),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    top, left = (height - nh) // 2, (width - nw) // 2
    return cv2.copyMakeBorder(frame, top, height - nh - top, left, width - nw - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))

def convert(folder, out_dir, fps, width, height, recursive, codec, max_frames):
    imgs = images_in(folder, recursive)
    if max_frames:
        imgs = imgs[:max_frames]
    if not imgs:
        print(f"[SKIP] No images found in {folder}")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", folder.name).strip("._") or "folder"
    out_path = out_dir / f"{name}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {out_path}; try --codec mp4v.")
    count = 0
    try:
        for img_path in imgs:
            frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if frame is None:
                print(f"[WARN] Cannot read: {img_path}")
                continue
            writer.write(fit_frame(frame, width, height))
            count += 1
            if count and count % 500 == 0:
                print(f"  {folder.name}: {count}/{len(imgs)} frames")
    finally:
        writer.release()

    if count == 0:
        out_path.unlink(missing_ok=True)
        return None
    duration = count / fps
    print(f"[OK] {folder.name}: {count} frames, {duration:.1f}s -> {out_path}")
    return {"recording_folder": folder.name, "source_folder": str(folder.resolve()),
            "video_path": str(out_path.resolve()), "frames_written": count, "fps": fps,
            "duration_seconds": round(duration, 3), "width": width, "height": height}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Parent folder containing recording folders")
    p.add_argument("--output", required=True, help="Where MP4s and inventory CSV will be saved")
    p.add_argument("--fps", type=float, default=5.0, help="Playback FPS (default 5)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--flat", action="store_true", help="Do not search nested folders")
    p.add_argument("--codec", default="mp4v", help="Four-character codec, default mp4v")
    p.add_argument("--max-frames", type=int, default=None, help="Optional quick-test limit per folder")
    p.add_argument("--include-root", action="store_true", help="Also convert images directly in input root")
    a = p.parse_args()
    root, out_dir = Path(a.input).expanduser(), Path(a.output).expanduser()
    if not root.is_dir():
        raise SystemExit(f"Input folder not found: {root}")
    if a.fps <= 0 or a.width <= 0 or a.height <= 0 or len(a.codec) != 4:
        raise SystemExit("FPS/dimensions must be positive and codec must be four characters.")
    folders = sorted([x for x in root.iterdir() if x.is_dir()], key=natural_key)
    if a.include_root and images_in(root, False):
        folders.insert(0, root)
    if not folders:
        raise SystemExit("No subfolders found; --input should be the parent of the 23 folders.")
    results = []
    print(f"Found {len(folders)} folders.")
    for folder in folders:
        r = convert(folder, out_dir, a.fps, a.width, a.height,
                    not a.flat, a.codec, a.max_frames)
        if r:
            results.append(r)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "generated_video_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["recording_folder", "source_folder", "video_path", "frames_written",
                  "fps", "duration_seconds", "width", "height"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)
    print(f"Done: {len(results)} videos. Inventory: {csv_path}")

if __name__ == "__main__":
    main()
