"""
YOLO Pretrained Object Detection — 5 Classes
=============================================
Classes  : bus, car, truck, person, motorcycle/bike
Models   : YOLOv8n (default) — works with any YOLO model
No training or dataset required!

Install:
    pip install ultralytics opencv-python

Usage:
    Image  → python yolo_detect.py --source image.jpg
    Video  → python yolo_detect.py --source video.mp4
    Webcam → python yolo_detect.py --source 0

Controls:
    +  →  Increase confidence by 0.05
    -  →  Decrease confidence by 0.05
    q  →  Quit
"""

import cv2
import argparse
import os
from pathlib import Path
from ultralytics import YOLO

# ══════════════════════════════════════════════════════════
#  5 TARGET CLASSES  (Standard COCO IDs)
# ══════════════════════════════════════════════════════════
TARGET_CLASSES = {
    0: ("person",      (0,   0,   255)),   # Red
    2: ("car",         (0,   255,   0)),   # Green
    3: ("motorcycle",  (255, 255,   0)),   # Cyan
    5: ("bus",         (0,   165, 255)),   # Orange
    7: ("truck",       (255,  0,    0)),   # Blue
}
TARGET_IDS = set(TARGET_CLASSES.keys())

CONF_STEP = 0.05
CONF_MIN  = 0.05
CONF_MAX  = 0.95


# ══════════════════════════════════════════════════════════
#  LEFT HUD — class counts
# ══════════════════════════════════════════════════════════
def draw_left_hud(frame, counts):
    line_h  = 30
    panel_w = 220
    panel_h = line_h * len(TARGET_CLASSES) + 16
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (panel_w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    y = 30
    for cls_id, (cls_name, color) in TARGET_CLASSES.items():
        count      = counts[cls_name]
        dot_color  = color if count > 0 else (80, 80, 80)
        text_color = (255, 255, 255) if count > 0 else (130, 130, 130)
        cv2.circle(frame, (20, y - 6), 7, dot_color, -1)
        cv2.putText(frame, f"{cls_name}: {count}", (36, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, text_color, 2)
        y += line_h


# ══════════════════════════════════════════════════════════
#  RIGHT HUD — confidence panel
# ══════════════════════════════════════════════════════════
def draw_conf_panel(frame, conf):
    h, w = frame.shape[:2]

    panel_w = 185
    panel_h = 120
    x1 = w - panel_w - 10
    y1 = 10
    x2 = w - 10
    y2 = y1 + panel_h

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Border
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), 1)

    # Title
    cv2.putText(frame, "CONFIDENCE", (x1 + 22, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # Color based on confidence level
    if conf >= 0.70:
        val_color = (0, 220, 0)       # Green  — high
    elif conf >= 0.40:
        val_color = (0, 200, 255)     # Yellow — medium
    else:
        val_color = (60, 60, 255)     # Red    — low

    # Big confidence number
    cv2.putText(frame, f"{conf:.2f}", (x1 + 38, y1 + 72),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, val_color, 3)

    # Progress bar
    bar_x1  = x1 + 12
    bar_x2  = x2 - 12
    bar_y   = y2 - 16
    bar_w   = bar_x2 - bar_x1
    filled  = int(bar_w * conf)

    cv2.rectangle(frame, (bar_x1, bar_y - 8), (bar_x2, bar_y + 2), (55, 55, 55), -1)
    cv2.rectangle(frame, (bar_x1, bar_y - 8), (bar_x1 + filled, bar_y + 2), val_color, -1)

    # Hint text below panel
    cv2.putText(frame, "[+] up   [-] down", (x1 + 22, y2 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1)


# ══════════════════════════════════════════════════════════
#  DRAW BOUNDING BOXES
# ══════════════════════════════════════════════════════════
def draw_boxes(frame, results, conf_threshold):
    counts = {info[0]: 0 for info in TARGET_CLASSES.values()}

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in TARGET_IDS:
                continue

            conf            = float(box.conf[0])
            label, color    = TARGET_CLASSES[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            counts[label]  += 1

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label tag
            tag = f"{label}  {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 12), (x1 + tw + 10, y1), color, -1)
            cv2.putText(frame, tag, (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Draw both HUD panels
    draw_left_hud(frame, counts)
    draw_conf_panel(frame, conf_threshold)

    return frame, counts


# ══════════════════════════════════════════════════════════
#  IMAGE DETECTION  (interactive +/- confidence)
# ══════════════════════════════════════════════════════════
def detect_image(model, source, conf, iou, output_dir):
    print(f"\n[INFO] Image     : {source}")
    print(f"[INFO] Controls  : [+] increase conf  [-] decrease conf  [any other key] save & close\n")

    original     = cv2.imread(source)
    if original is None:
        raise FileNotFoundError(f"[ERROR] Cannot read image: {source}")

    current_conf = conf

    while True:
        frame         = original.copy()
        results       = model.predict(frame, conf=current_conf, iou=iou, verbose=False)
        frame, counts = draw_boxes(frame, results, current_conf)

        cv2.imshow("YOLO Detection  [+/-] confidence  [any key] save & close", frame)
        key = cv2.waitKey(0) & 0xFF

        if key == ord('+') or key == ord('='):
            current_conf = min(CONF_MAX, round(current_conf + CONF_STEP, 2))
            print(f"[+] Confidence → {current_conf:.2f}")

        elif key == ord('-') or key == ord('_'):
            current_conf = max(CONF_MIN, round(current_conf - CONF_STEP, 2))
            print(f"[-] Confidence → {current_conf:.2f}")

        else:
            # Save and exit
            os.makedirs(output_dir, exist_ok=True)
            out_path = os.path.join(output_dir, f"det_{Path(source).name}")
            cv2.imwrite(out_path, frame)
            total = sum(counts.values())

            print(f"\n{'='*42}")
            print(f"   DETECTION SUMMARY")
            print(f"{'='*42}")
            for cls_name, count in counts.items():
                status = "OK" if count > 0 else "--"
                print(f"   [{status}]  {cls_name:<15}  {count} detected")
            print(f"{'─'*42}")
            print(f"   Confidence used  :  {current_conf:.2f}")
            print(f"   Total objects    :  {total}")
            print(f"   Output saved     :  {out_path}")
            print(f"{'='*42}\n")
            break

    cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════
#  VIDEO / WEBCAM DETECTION  (live +/- confidence)
# ══════════════════════════════════════════════════════════
def detect_video(model, source, conf, iou, output_dir, save, show):
    src   = int(source) if str(source).isdigit() else source
    label = "webcam" if isinstance(src, int) else source
    print(f"\n[INFO] Source    : {label}")
    print(f"[INFO] Controls  : [+] increase conf  [-] decrease conf  [q] quit\n")

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise IOError(f"[ERROR] Cannot open: {src}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30

    writer = None
    if save and not isinstance(src, int):
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"det_{Path(str(source)).name}")
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        print(f"[INFO] Saving video → {out_path}")

    current_conf = conf
    frame_count  = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results       = model.predict(frame, conf=current_conf, iou=iou, verbose=False)
        frame, counts = draw_boxes(frame, results, current_conf)

        if writer:
            writer.write(frame)

        if show:
            display_frame = cv2.resize(frame, (1280, 720))
            cv2.imshow("YOLO Detection  [+/-] confidence  [q] quit", display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('+') or key == ord('='):
                current_conf = min(CONF_MAX, round(current_conf + CONF_STEP, 2))
                print(f"[+] Confidence → {current_conf:.2f}")
            elif key == ord('-') or key == ord('_'):
                current_conf = max(CONF_MIN, round(current_conf - CONF_STEP, 2))
                print(f"[-] Confidence → {current_conf:.2f}")

        frame_count += 1

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"\n[OK] Done — {frame_count} frames processed.")


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="YOLO Detection — bus | car | truck | person | motorcycle  (+/- confidence)"
    )
    parser.add_argument("--source",  default="0",
                        help="Image/video path or 0 for webcam (default: 0)")
    parser.add_argument("--model",   default="yolov8n.pt",
                        help="YOLO weights (default: yolov8n.pt)")
    parser.add_argument("--conf",    type=float, default=0.40,
                        help="Starting confidence threshold (default: 0.40)")
    parser.add_argument("--iou",     type=float, default=0.45,
                        help="IoU/NMS threshold (default: 0.45)")
    parser.add_argument("--output",  default="./output",
                        help="Output folder (default: ./output)")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip saving output")
    parser.add_argument("--no-show", action="store_true",
                        help="Skip display window")
    args = parser.parse_args()

    print(f"\n{'='*42}")
    print(f"   YOLO Object Detection")
    print(f"{'='*42}")
    print(f"   Model   : {args.model}")
    print(f"   Source  : {args.source}")
    print(f"   Conf    : {args.conf}  (press +/- to adjust live)")
    print(f"   IoU     : {args.iou}")
    print(f"{'='*42}")
    print("\n[INFO] Loading model... (auto-downloads ~6MB if not found)\n")

    model = YOLO(args.model)

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    is_image  = Path(args.source).suffix.lower() in img_exts

    if is_image:
        detect_image(
            model      = model,
            source     = args.source,
            conf       = args.conf,
            iou        = args.iou,
            output_dir = args.output,
        )
    else:
        detect_video(
            model      = model,
            source     = args.source,
            conf       = args.conf,
            iou        = args.iou,
            output_dir = args.output,
            save       = not args.no_save,
            show       = not args.no_show,
        )


if __name__ == "__main__":
    main()