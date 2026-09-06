"""
Real-time solid waste detection on Raspberry Pi 5.
Model: github.com/Mahender2023/yolo-solid-waste-detection

Reads from the Pi camera, runs YOLO inference every N frames, and renders:
  - Left panel : live camera feed with bounding boxes + labels
  - Right panel: running tally of all detected waste classes

Setup (on the Pi):
    pip install ultralytics opencv-python numpy
    # optional but preferred for Pi camera:
    pip install picamera2
    # place best12_20.pt (YOLOv12) or best11_20.pt (YOLOv11) next to this script

Usage:
    python pi_waste_detector.py
    python pi_waste_detector.py --model best11_20.pt
    python pi_waste_detector.py --conf 0.35 --every 10
    python pi_waste_detector.py --width 640 --height 480
    python pi_waste_detector.py --camera rpicam      # force rpicam-vid backend
    python pi_waste_detector.py --camera cv2         # force OpenCV webcam (Windows/testing)

Press  q  to quit. Detection summary is printed to the terminal on exit.
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).parent
DEFAULT_MODEL = SCRIPT_DIR / "Kaggletests" / "garbage_ncnn_model"

# Sidebar layout
PANEL_W = 300
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SM = 0.52
FONT_THICK = 1
ROW_H = 30          # pixels per entry in the detection list

_class_colors: dict = {}


def _class_color(name: str) -> tuple:
    """Stable BGR color derived from class name."""
    if name not in _class_colors:
        h = abs(hash(name)) % 180
        hsv = np.uint8([[[h, 200, 220]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0].tolist()
        _class_colors[name] = tuple(bgr)
    return _class_colors[name]


def draw_detections(frame: np.ndarray, result) -> np.ndarray:
    """Overlay bounding boxes and labels on frame (in place)."""
    if result is None or result.boxes is None:
        return frame
    names = result.names
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = names[cls_id]
        color = _class_color(label)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, FONT, FONT_SM, FONT_THICK)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 4),
                    FONT, FONT_SM, (255, 255, 255), FONT_THICK, cv2.LINE_AA)
    return frame


def build_sidebar(tally: Counter, panel_h: int) -> np.ndarray:
    """Build the right-hand detection-tally panel."""
    panel = np.full((panel_h, PANEL_W, 3), 28, dtype=np.uint8)

    cv2.putText(panel, "Detections", (10, 26),
                FONT, 0.65, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(panel, (8, 34), (PANEL_W - 8, 34), (70, 70, 70), 1)

    y = 60
    for label, count in tally.most_common():
        if y + ROW_H > panel_h:
            break
        color = _class_color(label)
        cv2.circle(panel, (18, y - 5), 7, color, -1)
        cv2.putText(panel, label, (32, y),
                    FONT, FONT_SM, (220, 220, 220), FONT_THICK, cv2.LINE_AA)
        cnt_str = str(count)
        (tw, _), _ = cv2.getTextSize(cnt_str, FONT, FONT_SM, FONT_THICK)
        cv2.putText(panel, cnt_str, (PANEL_W - tw - 10, y),
                    FONT, FONT_SM, (160, 230, 160), FONT_THICK, cv2.LINE_AA)
        y += ROW_H

    return panel


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------

def _open_rpicam(width: int, height: int):
    """Spawn rpicam-vid piping raw YUV420 (I420) frames to stdout."""
    import subprocess
    cmd = [
        "rpicam-vid",
        "--width", str(width),
        "--height", str(height),
        "--framerate", "30",
        "--codec", "yuv420",
        "--timeout", "0",   # run indefinitely
        "--nopreview",
        "-o", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    print("Camera: rpicam-vid")
    # tuple layout: (kind, proc, width, height)
    return ("rpicam", proc, width, height)


def _open_picamera2(width: int, height: int):
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(
        main={"format": "RGB888", "size": (width, height)}
    ))
    cam.start()
    print("Camera: picamera2")
    return ("picamera2", cam)


def _open_cv2(width: int, height: int, device: int = 0):
    import platform
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    cap = cv2.VideoCapture(device, backend)
    if not cap.isOpened():
        raise RuntimeError(f"No camera found at device {device}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    print(f"Camera: OpenCV VideoCapture({device})")
    return ("cv2", cap)


def open_camera(width: int, height: int, mode: str = "auto", device: int = 0):
    """mode: 'rpicam' | 'picamera2' | 'cv2' | 'auto'  (auto tries in that order)"""
    if mode == "rpicam":
        return _open_rpicam(width, height)
    if mode == "picamera2":
        return _open_picamera2(width, height)
    if mode == "cv2":
        return _open_cv2(width, height, device)
    # auto
    for fn in (_open_rpicam, _open_picamera2):
        try:
            return fn(width, height)
        except Exception:
            pass
    return _open_cv2(width, height, device)


def read_frame(cam_info):
    kind = cam_info[0]
    if kind == "rpicam":
        _, proc, w, h = cam_info
        frame_bytes = w * h * 3 // 2
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            return False, None
        yuv = np.frombuffer(raw, dtype=np.uint8).reshape((h * 3 // 2, w))
        return True, cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
    if kind == "picamera2":
        return True, cv2.cvtColor(cam_info[1].capture_array(), cv2.COLOR_RGB2BGR)
    return cam_info[1].read()


def release_camera(cam_info):
    kind = cam_info[0]
    if kind == "rpicam":
        cam_info[1].terminate()
    elif kind == "picamera2":
        cam_info[1].stop()
    else:
        cam_info[1].release()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pi 5 solid waste detector")
    parser.add_argument("--model", default=str(DEFAULT_MODEL),
                        help="Path to YOLO weights (default: best12_20.pt)")
    parser.add_argument("--conf", type=float, default=0.3,
                        help="Confidence threshold (default: 0.3)")
    parser.add_argument("--every", type=int, default=5,
                        help="Run inference every N frames (default: 5)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--tally-conf", type=float, default=0.6,
                        help="Min confidence to count a detection in the tally (default: 0.6)")
    parser.add_argument("--camera", choices=["auto", "rpicam", "picamera2", "cv2"],
                        default="auto",
                        help="Camera backend (default: auto — tries rpicam → picamera2 → cv2)")
    parser.add_argument("--device", type=int, default=0,
                        help="Camera device index for cv2 backend (default: 0, try 1 or 2 for external webcam)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        return

    print(f"Loading model: {model_path.name}")
    model = YOLO(str(model_path))
    print(f"Classes: {list(model.names.values())}")

    cam_info = open_camera(args.width, args.height, args.camera, args.device)

    tally: Counter = Counter()       # cumulative detections
    last_tally_time: dict = {}       # class -> timestamp last counted, for cooldown
    COOLDOWN_S = 3.0                 # seconds before the same class can be counted again
    last_result = None
    frame_idx = 0
    fps = 0.0
    t_last_infer = time.time()

    win = "Waste Detector  [q to quit]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = read_frame(cam_info)
            if not ok:
                print("Camera read failed — exiting.")
                break

            frame_idx += 1

            if frame_idx % args.every == 0:
                results = model.predict(frame, conf=args.conf, verbose=False)
                last_result = results[0] if results else None

                if last_result and last_result.boxes is not None:
                    now = time.time()
                    for box in last_result.boxes:
                        label = last_result.names[int(box.cls[0])]
                        conf = float(box.conf[0])
                        if conf >= args.tally_conf:
                            last_seen = last_tally_time.get(label, 0)
                            if now - last_seen >= COOLDOWN_S:
                                tally[label] += 1
                                last_tally_time[label] = now

                now = time.time()
                fps = args.every / max(now - t_last_infer, 1e-6)
                t_last_infer = now

            annotated = frame.copy()
            draw_detections(annotated, last_result)
            cv2.putText(annotated,
                        f"FPS {fps:.1f}  frame {frame_idx}  infer every {args.every}f",
                        (8, 20), FONT, 0.50, (0, 255, 80), 1, cv2.LINE_AA)

            h = annotated.shape[0]
            sidebar = build_sidebar(tally, h)
            cv2.imshow(win, np.hstack([annotated, sidebar]))

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        release_camera(cam_info)
        cv2.destroyAllWindows()

    if tally:
        print("\nDetection summary:")
        for label, count in tally.most_common():
            print(f"  {label:30s} {count}")
    else:
        print("\nNo detections recorded.")


if __name__ == "__main__":
    main()
