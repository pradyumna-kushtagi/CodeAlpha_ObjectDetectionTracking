# Object Detection and Tracking

A real-time object detection and tracking app. It reads a webcam or a video file, detects objects with YOLO-World, tracks them across frames with Deep SORT, and shows labelled boxes with persistent tracking IDs.

Built as part of the CodeAlpha Artificial Intelligence internship (Task 4: Object Detection and Tracking).

## Features

- Real-time input from a webcam or a video file (OpenCV)
- Detection with a pre-trained YOLO-World model
- Detect any objects by name, with no retraining (for example pillow, mobile phone, tube light, ceiling fan)
- Tracking with Deep SORT, so each object keeps the same ID while it moves
- Live display with labels, tracking IDs, and an FPS counter
- Optional saving of the annotated video

## Tech Stack

- Python
- Ultralytics YOLO-World (open-vocabulary object detection)
- deep-sort-realtime (Deep SORT tracking)
- OpenCV (video input and display)
- uv (package and environment management)

## Project Structure

```
CodeAlpha_ObjectDetectionTracking/
    track.py            Detection and tracking application
    pyproject.toml      Project dependencies
    uv.lock             Locked dependency versions
```

## Setup

Requires Python, [uv](https://docs.astral.sh/uv/), and Git (one dependency is installed from GitHub).

```powershell
git clone https://github.com/pradyumna-kushtagi/CodeAlpha_ObjectDetectionTracking.git
cd CodeAlpha_ObjectDetectionTracking
uv sync
```

## Usage

Run with the default webcam:

```powershell
uv run python track.py
```

Choose which objects to detect:

```powershell
uv run python track.py --classes "pillow,mobile phone,tube light,ceiling fan"
```

Use a video file, and optionally save the result:

```powershell
uv run python track.py --source video.mp4 --output result.mp4
```

Use a different camera:

```powershell
uv run python track.py --source 1
```

Press `q` in the video window to quit. The first run downloads the model files, so internet access is needed once.

## How It Works

1. OpenCV reads a frame from the webcam or video file.
2. YOLO-World detects the objects named in the class list and returns bounding boxes with confidence scores.
3. Deep SORT matches the detections to existing tracks using motion prediction and appearance features, and assigns a persistent ID to each object.
4. Confirmed tracks are drawn on the frame with a label and ID, and the frame is displayed in real time.

## Customizing

- Edit `DEFAULT_CLASSES` in `track.py`, or pass `--classes`, to change the objects detected.
- Adjust `CONFIDENCE` in `track.py` to make detection stricter or looser.
- Lower `IMAGE_SIZE` in `track.py` for more speed, or raise it for more accuracy.

## Notes

- Speed depends on the hardware. On a laptop CPU the frame rate is low, and a GPU gives real-time performance.
- Open-vocabulary detection is less precise than a model trained on a fixed list of classes. If a label is wrong, try a different wording for the object name.
- `setuptools<80` is pinned because the Deep SORT package needs `pkg_resources`, which newer setuptools versions removed.