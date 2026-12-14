import argparse
import time

import cv2
import torch
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLOWorld

MODEL_NAME = "yolov8s-worldv2.pt"
CONFIDENCE = 0.25
IMAGE_SIZE = 416
WINDOW_NAME = "Object Detection and Tracking (press q to quit)"

# Edit this list to detect different objects. Plain English names work.
DEFAULT_CLASSES = [
    "pillow",
    "mobile phone",
    "tube light",
    "ceiling fan",
    "bottle",
    "chair",
    "bed",
    "laptop",
    "clock",
    "book",
    "backpack",
    "cup",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time object detection and tracking")
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (for example 0) or path to a video file. Default: 0",
    )
    parser.add_argument(
        "--classes",
        default=None,
        help="Comma-separated objects to detect, for example: pillow,mobile phone,ceiling fan",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the annotated video, for example output.mp4",
    )
    return parser.parse_args()


def color_for(track_id: int) -> tuple:
    return (
        (37 * track_id) % 200 + 55,
        (91 * track_id) % 200 + 55,
        (53 * track_id) % 200 + 55,
    )


def open_source(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        capture = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return capture
    return cv2.VideoCapture(source)


def draw_track(frame, track) -> None:
    left, top, right, bottom = (int(v) for v in track.to_ltrb())
    color = color_for(int(track.track_id))
    label = f"{track.get_det_class()} #{track.track_id}"

    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    label_top = max(top - text_h - baseline - 6, 0)
    cv2.rectangle(frame, (left, label_top), (left + text_w + 8, label_top + text_h + baseline + 6), color, -1)
    cv2.putText(
        frame,
        label,
        (left + 4, label_top + text_h + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )


def main() -> None:
    args = parse_args()

    classes = (
        [name.strip() for name in args.classes.split(",") if name.strip()]
        if args.classes
        else DEFAULT_CLASSES
    )

    capture = open_source(args.source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    model = YOLOWorld(MODEL_NAME)
    model.set_classes(classes)
    print(f"Detecting: {', '.join(classes)}")

    use_gpu = torch.cuda.is_available()
    tracker = DeepSort(
        max_age=30,
        n_init=3,
        embedder="mobilenet",
        half=use_gpu,
        embedder_gpu=use_gpu,
    )

    writer = None
    if args.output:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = capture.get(cv2.CAP_PROP_FPS) or 30
        writer = cv2.VideoWriter(
            args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
        )

    previous_time = time.time()

    while True:
        success, frame = capture.read()
        if not success:
            break

        result = model.predict(frame, conf=CONFIDENCE, imgsz=IMAGE_SIZE, verbose=False)[0]

        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = float(box.conf[0])
            class_name = result.names[int(box.cls[0])]
            detections.append(([x1, y1, x2 - x1, y2 - y1], confidence, class_name))

        tracks = tracker.update_tracks(detections, frame=frame)
        for track in tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue
            draw_track(frame, track)

        now = time.time()
        fps = 1.0 / max(now - previous_time, 1e-6)
        previous_time = now
        cv2.putText(
            frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

        if writer is not None:
            writer.write(frame)

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()