# RetroLens HD — 60/120 FPS Async Hand-Portal Engine

Real-time fullscreen hand-tracked visual portal and retro filter engine built with Python, OpenCV, and MediaPipe Tasks (`HandLandmarker` + `ImageSegmenter`) in a decoupled 3-thread architecture with One-Euro motion smoothing.

## Key Capabilities
- **Decoupled 3-Thread Pipeline:** Separate camera capture, downscaled vision inference, and high-FPS render loop targeting 60 / 120 FPS.
- **One-Euro Smoothing & Zero Clutter:** Low-latency corner tracking for 2D Quad, Bowtie, and 3D Dual-Split portal geometry without noisy landmark overlays.
- **On-the-Fly Resolution & Pacing:** Switch dynamically between `1280x720` (120 FPS) and `1920x1080` FHD, plus lock portals mid-air.

## Requirements
- Python 3.8+
- Webcam

## Setup & Run
```bash
git clone https://github.com/VannXD0/python-handtrack.git
cd python-handtrack

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
python main.py
```

On first launch, `main.py` automatically downloads `hand_landmarker.task` and `selfie_segmenter.tflite` from Google MediaPipe storage if they are not already present locally.

## Controls
- **Spread thumb & index of both hands:** Open hand-tracked portal
- **Pinch thumb + pinky (or touch both index fingertips):** Cycle filters
- **Fist both hands / `C`:** Toggle 2D / 3D Split geometry mode
- **`N` / `P` / `Space` / Arrow Left-Right:** Next / previous filter
- **`L`:** Lock / unlock portal in mid-air
- **`R`:** Toggle 720p HD / 1080p FHD render canvas
- **`T`:** Cycle target FPS (`120` / `60` / Unlocked)
- **`E`:** Toggle spark particles
- **`K`:** Toggle HD clarity sharpening
- **`S`:** Save screenshot to `captures/`
- **`H`:** Toggle HUD overlay
- **`F` / `F11`:** Toggle fullscreen / windowed mode
- **`Q` / `ESC`:** Quit
