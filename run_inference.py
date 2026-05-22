"""
Marine debris inference script using the trained YOLOv11s segmentation model.
Run on a single image, a folder of images, or a video file.

Usage:
    python run_inference.py                          # runs on a sample video
    python run_inference.py --source path/to/image.jpg
    python run_inference.py --source path/to/video.avi
    python run_inference.py --source path/to/folder/
    python run_inference.py --model det              # use detection model instead
    python run_inference.py --no-show --save         # save AVI + MP4, don't display

Requires ffmpeg on PATH for MP4 conversion (https://ffmpeg.org/download.html).
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

# Paths relative to this script's location
SCRIPT_DIR = Path(__file__).parent
MODEL_PATHS = {
    "seg": SCRIPT_DIR / "OBJECT-DETECTION-20260522/OBJECT-DETECTION/FloW- YOLO11s-seg10/weights/best.pt",
    "det": SCRIPT_DIR / "OBJECT-DETECTION-20260522/OBJECT-DETECTION/FloW-YOLOv11n-det11/weights/best.pt",
}
DEFAULT_SOURCE = SCRIPT_DIR / "Video_Sequence_001_050-004/Sequence_1.avi"


def convert_to_mp4(avi_path: Path):
    import cv2
    mp4_path = avi_path.with_suffix(".mp4")
    print(f"Converting to MP4: {mp4_path.name} ...")

    cap = cv2.VideoCapture(str(avi_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(mp4_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"MP4 saved: {mp4_path}")


def main():
    parser = argparse.ArgumentParser(description="Run marine debris detection")
    parser.add_argument("--source", type=str, default=str(DEFAULT_SOURCE),
                        help="Image, video, or folder to run inference on")
    parser.add_argument("--model", choices=["seg", "det"], default="seg",
                        help="Model to use: seg (segmentation, default) or det (detection)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--save", action="store_true",
                        help="Save annotated AVI + MP4 results to runs/ folder")
    parser.add_argument("--no-show", action="store_true",
                        help="Don't display results in a window")
    args = parser.parse_args()

    model_path = MODEL_PATHS[args.model]
    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        return

    source = Path(args.source)
    if not source.exists():
        print(f"ERROR: Source not found at {source}")
        return

    print(f"Model : {args.model} — {model_path.name}")
    print(f"Source: {source}")
    print(f"Conf  : {args.conf}")
    print()

    model = YOLO(str(model_path))

    results = model.predict(
        source=str(source),
        conf=args.conf,
        show=not args.no_show,
        save=args.save,
        vid_stride=1,
        stream=True,
    )

    save_dir = None
    total_frames = 0
    total_detections = 0

    for result in results:
        total_frames += 1
        count = len(result.boxes) if result.boxes is not None else 0
        total_detections += count
        if count > 0:
            print(f"Frame {total_frames:4d}: {count} detection(s)")
        if save_dir is None and hasattr(result, "save_dir"):
            save_dir = Path(result.save_dir)

    print()
    print(f"Done. Processed {total_frames} frame(s), "
          f"{total_detections} total detection(s).")

    if args.save and save_dir is not None:
        print(f"AVI results saved to: {save_dir}")
        for avi_file in save_dir.glob("*.avi"):
            convert_to_mp4(avi_file)


if __name__ == "__main__":
    main()