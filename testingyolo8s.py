from ultralytics import YOLO
import cv2
import sys

model = YOLO("yolov8s.pt")

image_path = sys.argv[1].strip()       # ← .strip() removes accidental spaces

conf = 0.4

# Check if input is video or image
is_video = image_path.endswith(('.mp4', '.avi', '.mov', '.mkv'))

if is_video:
    cap = cv2.VideoCapture(image_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf)
        output = results[0].plot()

        h, w, _ = output.shape
        text = f"Conf: {conf:.2f} | +/- adjust | q quit"
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        x = w - text_w - 10
        y = 30
        cv2.rectangle(output, (x - 5, y - text_h - 5), (x + text_w + 5, y + 5), (0, 0, 0), -1)
        cv2.putText(output, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Detection Result", output)

        key = cv2.waitKey(1) & 0xFF       # ← waitKey(1) for video, not 0
        if key == ord('+') or key == ord('='):
            conf = min(1.0, round(conf + 0.05, 2))
            print(f"Confidence: {conf}")
        elif key == ord('-'):
            conf = max(0.05, round(conf - 0.05, 2))
            print(f"Confidence: {conf}")
        elif key == ord('q'):
            break

    cap.release()

else:
    # Image mode
    while True:
        results = model(image_path, conf=conf)
        output = results[0].plot()

        h, w, _ = output.shape
        text = f"Conf: {conf:.2f} | +/- adjust | q quit"
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        x = w - text_w - 10
        y = 30
        cv2.rectangle(output, (x - 5, y - text_h - 5), (x + text_w + 5, y + 5), (0, 0, 0), -1)
        cv2.putText(output, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Detection Result", output)

        key = cv2.waitKey(0) & 0xFF
        if key == ord('+') or key == ord('='):
            conf = min(1.0, round(conf + 0.05, 2))
            print(f"Confidence: {conf}")
        elif key == ord('-'):
            conf = max(0.05, round(conf - 0.05, 2))
            print(f"Confidence: {conf}")
        elif key == ord('q'):
            break

cv2.destroyAllWindows()