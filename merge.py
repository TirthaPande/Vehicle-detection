from ultralytics import YOLO
import cv2
import sys
import torch
from collections import defaultdict

model_n = YOLO("yolov8n.pt")
model_s = YOLO("yolov8s.pt")

source = sys.argv[1].strip()
conf = 0.4
iou_threshold = 0.5

CLASS_COLORS = {
    "person":        (255, 0,   0),
    "bicycle":       (0,   255, 255),
    "car":           (0,   255, 0),
    "motorcycle":    (0,   0,   255),
    "bus":           (255, 165, 0),
    "truck":         (128, 0,   128),
    "traffic light": (0,   255, 128),
    "stop sign":     (255, 0,   128),
}
DEFAULT_COLOR = (200, 200, 200)

def get_color(class_name):
    return CLASS_COLORS.get(class_name, DEFAULT_COLOR)


# ─── Temporal smoother ────────────────────────────────────────────────────────
class TrackSmoother:
    """
    Keeps an exponential-moving-average of each tracked box and suppresses
    detections that haven't been seen for `max_missing` frames.
    """
    def __init__(self, alpha=0.4, max_missing=5):
        self.alpha       = alpha        # EMA weight for new detections (lower = smoother)
        self.max_missing = max_missing  # frames before a track is dropped
        self.tracks      = {}           # track_id -> {box, cls, conf, missing}

    def update(self, boxes, scores, labels, track_ids):
        seen = set()

        for box, score, label, tid in zip(boxes, scores, labels, track_ids):
            tid = int(tid)
            seen.add(tid)
            box = box.tolist()

            if tid not in self.tracks:
                # First time we see this track — initialise directly
                self.tracks[tid] = {
                    "box":     box,
                    "cls":     int(label),
                    "conf":    float(score),
                    "missing": 0,
                }
            else:
                t = self.tracks[tid]
                # EMA smooth the bounding box
                t["box"]  = [self.alpha * b + (1 - self.alpha) * p
                              for b, p in zip(box, t["box"])]
                t["conf"]    = float(score)
                t["cls"]     = int(label)
                t["missing"] = 0

        # Age tracks that weren't detected this frame
        for tid in list(self.tracks):
            if tid not in seen:
                self.tracks[tid]["missing"] += 1
                if self.tracks[tid]["missing"] > self.max_missing:
                    del self.tracks[tid]

    def get_stable_tracks(self):
        return self.tracks          # {tid: {box, cls, conf, missing}}


smoother = TrackSmoother(alpha=0.4, max_missing=5)


# ─── Merge detections from two models then NMS ───────────────────────────────
def merge_and_nms(results_n, results_s, iou_thresh=0.5):
    boxes_n  = results_n.boxes.xyxy
    scores_n = results_n.boxes.conf
    labels_n = results_n.boxes.cls

    boxes_s  = results_s.boxes.xyxy
    scores_s = results_s.boxes.conf
    labels_s = results_s.boxes.cls

    if len(boxes_n) == 0 and len(boxes_s) == 0:
        return torch.tensor([]), torch.tensor([]), torch.tensor([])

    all_boxes  = torch.cat([boxes_n,  boxes_s],  dim=0)
    all_scores = torch.cat([scores_n, scores_s], dim=0)
    all_labels = torch.cat([labels_n, labels_s], dim=0)

    keep = torch.ops.torchvision.nms(all_boxes, all_scores, iou_thresh)
    return all_boxes[keep], all_scores[keep], all_labels[keep]


# ─── Tracking via YOLO built-in ByteTrack ────────────────────────────────────
# We use model_s for tracking (it's more accurate) and model_n only for merging
gen_n = model_n(source, conf=conf, stream=True)
gen_s = model_s.track(
    source,
    conf=conf,
    stream=True,
    tracker="bytetrack.yaml",   # built-in tracker — stable IDs across frames
    persist=True,               # keep tracker state between frames
)

for results_n, results_s in zip(gen_n, gen_s):

    # ── 1. Merge detections ──────────────────────────────────────────────────
    merged_boxes, merged_scores, merged_labels = merge_and_nms(
        results_n, results_s, iou_threshold
    )

    # ── 2. Get track IDs from model_s tracker ───────────────────────────────
    if results_s.boxes.id is not None:
        track_ids = results_s.boxes.id          # IDs assigned by ByteTrack
        t_boxes   = results_s.boxes.xyxy
        t_scores  = results_s.boxes.conf
        t_labels  = results_s.boxes.cls
    else:
        # Tracker not ready yet (first frame) — use merged detections, fake IDs
        track_ids = torch.arange(len(merged_boxes)).float()
        t_boxes   = merged_boxes
        t_scores  = merged_scores
        t_labels  = merged_labels

    # ── 3. Feed into smoother ────────────────────────────────────────────────
    smoother.update(t_boxes, t_scores, t_labels, track_ids)

    # ── 4. Draw stable (smoothed) tracks ────────────────────────────────────
    img = results_s.orig_img.copy()

    for tid, info in smoother.get_stable_tracks().items():
        # Skip boxes that are still "coasting" (missing a few frames) — optional:
        # if info["missing"] > 0: continue   # uncomment for stricter display

        x1, y1, x2, y2 = map(int, info["box"])
        cls_name = model_s.names[info["cls"]]
        color    = get_color(cls_name)
        score    = info["conf"]

        # Box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Label + track id
        label_text = f"[{tid}] {cls_name} {score:.2f}"
        (lw, lh), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(img, (x1, y1 - lh - 8), (x1 + lw, y1), color, -1)
        cv2.putText(img, label_text, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    # ── 5. Legend ────────────────────────────────────────────────────────────
    legend_y = 30
    for cls_name, color in CLASS_COLORS.items():
        cv2.rectangle(img, (10, legend_y - 12), (30, legend_y + 2), color, -1)
        cv2.putText(img, cls_name, (35, legend_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        legend_y += 22

    # ── 6. Confidence HUD ────────────────────────────────────────────────────
    h, w, _ = img.shape
    text = f"Conf: {conf:.2f} | +/- adjust | q quit"
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    x = w - text_w - 10
    y = 30
    cv2.rectangle(img, (x - 5, y - text_h - 5), (x + text_w + 5, y + 5), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Stable Detection (n + s + ByteTrack)", img)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('+') or key == ord('='):
        conf = min(1.0, round(conf + 0.05, 2))
        print(f"Confidence: {conf}")
    elif key == ord('-'):
        conf = max(0.05, round(conf - 0.05, 2))
        print(f"Confidence: {conf}")
    elif key == ord('q'):
        break

cv2.destroyAllWindows()