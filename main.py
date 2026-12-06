# python-handtrack/main.py — RetroLens HD (60/120 FPS Async Hand-Portal Engine)
"""
RetroLens HD — Real-Time Fullscreen Hand-Tracked Portal & Retro Filter Engine.

Merges MediaPipe Tasks (HandLandmarker + ImageSegmenter) with RetroLens multi-mode
geometry (2D Quad, Bowtie, 3D Dual-Split) in a decoupled 3-thread architecture
for silky-smooth 60/120 FPS rendering with One-Euro motion smoothing and zero hand skeleton clutter.
"""

from __future__ import annotations

import ctypes
import math
import os
import random
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
CAPTURE_DIR = BASE_DIR / "captures"

HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
SELFIE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"


def ensure_model_file(dest: Path, url: str) -> None:
    """Download MediaPipe model asset once if missing locally."""
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        print(f"Downloading {dest.name} for first-time setup...")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        print(f"Note: could not download {dest.name} ({exc}); falling back if supported.")


# ---------------------------------------------------------------------------
# Windows High-DPI & Multimedia Timer Precision Helpers
# ---------------------------------------------------------------------------

def enable_windows_precision() -> Tuple[int, int]:
    """Enable Per-Monitor-V2 DPI awareness and 1ms timer resolution on Windows."""
    screen_w, screen_h = 1920, 1080
    if os.name == "nt":
        try:
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except Exception:
                    pass
        try:
            user32 = ctypes.windll.user32
            sw = int(user32.GetSystemMetrics(0))
            sh = int(user32.GetSystemMetrics(1))
            if sw >= 640 and sh >= 480:
                screen_w, screen_h = sw, sh
        except Exception:
            pass
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass
    return screen_w, screen_h


def disable_windows_precision() -> None:
    """Restore default Windows multimedia timer period."""
    if os.name == "nt":
        try:
            ctypes.windll.winmm.timeEndPeriod(1)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    cam_index: int = 0
    capture_width: int = 1280
    capture_height: int = 720
    capture_fps: int = 60

    # Render canvas defaults to native screen (capped at 1920x1080; toggle 720p/1080p via 'R')
    render_width: int = 1280
    render_height: int = 720
    fhd_width: int = 1920
    fhd_height: int = 1080
    windowed_width: int = 1280
    windowed_height: int = 720

    # Vision inference downscale for ultra-low-latency hand tracking
    vision_width: int = 480
    vision_height: int = 270
    seg_width: int = 256
    seg_height: int = 144

    # Frame pacing
    target_fps: int = 120
    fullscreen: bool = True

    # Normalized gesture thresholds (fraction of render_width)
    pinch_threshold_ratio: float = 0.036
    index_touch_ratio: float = 0.034
    fist_threshold_ratio: float = 0.072

    # Gesture debounce & cooldowns (seconds)
    pinch_hold_sec: float = 0.08
    fist_hold_sec: float = 0.22
    filter_cooldown_sec: float = 0.35
    mode_cooldown_sec: float = 1.25

    # One-Euro smoothing parameters
    euro_min_cutoff: float = 1.8
    euro_beta: float = 18.0
    euro_d_cutoff: float = 1.0
    max_extrapolate_sec: float = 0.025


# ---------------------------------------------------------------------------
# One-Euro Adaptive Landmark Smoother & Portal Interpolator
# ---------------------------------------------------------------------------

class OneEuroScalar:
    """Low-pass adaptive filter eliminating jitter while preserving fast motion."""

    def __init__(self, min_cutoff: float = 1.8, beta: float = 18.0, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: Optional[float] = None
        self.dx_prev: float = 0.0
        self.t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def update(self, x: float, t: float) -> Tuple[float, float]:
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = x
            self.dx_prev = 0.0
            self.t_prev = t
            return x, 0.0

        dt = max(1e-4, min(0.15, t - self.t_prev))
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat, dx_hat


class PointSmootherBank:
    """Manages One-Euro filters for up to 2 hands x 5 fingertips + wrist (12 points)."""

    def __init__(self, count: int, min_cutoff: float, beta: float, d_cutoff: float):
        self.filters = [
            (
                OneEuroScalar(min_cutoff, beta, d_cutoff),
                OneEuroScalar(min_cutoff, beta, d_cutoff),
            )
            for _ in range(count)
        ]
        self.last_pos: List[Tuple[float, float]] = [(0.5, 0.5)] * count
        self.last_vel: List[Tuple[float, float]] = [(0.0, 0.0)] * count
        self.last_update_t: float = 0.0
        self.active: bool = False

    def reset(self) -> None:
        for fx, fy in self.filters:
            fx.reset()
            fy.reset()
        self.active = False

    def ingest(self, pts_norm: List[Tuple[float, float]], t: float) -> None:
        for i, (px, py) in enumerate(pts_norm):
            if i >= len(self.filters):
                break
            sx, vx = self.filters[i][0].update(px, t)
            sy, vy = self.filters[i][1].update(py, t)
            self.last_pos[i] = (sx, sy)
            self.last_vel[i] = (vx, vy)
        self.last_update_t = t
        self.active = True

    def sample(self, now: float, max_extrap: float, w: int, h: int) -> List[Tuple[int, int]]:
        dt = max(0.0, min(max_extrap, now - self.last_update_t))
        # Subtle damping prevents overshoot when hand halts abruptly
        damp = 0.65
        out: List[Tuple[int, int]] = []
        for (px, py), (vx, vy) in zip(self.last_pos, self.last_vel):
            ex = max(0.0, min(1.0, px + vx * dt * damp))
            ey = max(0.0, min(1.0, py + vy * dt * damp))
            out.append((int(round(ex * w)), int(round(ey * h))))
        return out


# ---------------------------------------------------------------------------
# Filter Bank (Precomputed LUTs, Fast Half-Res Passes, Merged Retro + Main)
# ---------------------------------------------------------------------------

class FilterBank:
    """High-speed vectorized filter suite combining RetroLens + Main + Pro FX."""

    SEGMENTATION_FILTERS = {"GALAXY", "CYBER-VOID"}

    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self._build_caches(width, height)

    def _build_caches(self, w: int, h: int) -> None:
        self.w = w
        self.h = h

        # 1. Smooth Dual-Tone LUT (Orange highlights <-> Neon Magenta shadows)
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        for v in range(256):
            t = 1.0 / (1.0 + math.exp(-(v - 118) / 24.0))
            b = int(225 * (1.0 - t) + 12 * t)
            g = int(28 * (1.0 - t) + 150 * t)
            r = int(205 * (1.0 - t) + 255 * t)
            lut[v, 0] = (b, g, r)
        self.duotone_lut = lut

        # 2. High-contrast Leica Mono S-Curve LUT
        mono_lut = np.zeros((256, 1), dtype=np.uint8)
        for v in range(256):
            x = v / 255.0
            s = x * x * (3.0 - 2.0 * x)
            mono_lut[v, 0] = int(np.clip(s * 255.0, 0, 255))
        self.mono_lut = mono_lut

        # 3. Sepia transform matrix
        self.sepia_kernel = np.array(
            [
                [0.131, 0.534, 0.272],
                [0.168, 0.686, 0.349],
                [0.189, 0.769, 0.393],
            ],
            dtype=np.float32,
        )

        # 4. Precomputed Rainbow & Matrix byte-phase grids (zero np.sin per frame)
        xs = np.arange(w, dtype=np.int32)[None, :]
        ys = np.arange(h, dtype=np.int32)[:, None]
        self.rainbow_u8 = ((xs + ys) * 1.35).astype(np.uint8)
        self.matrix_u8 = ((xs * 2 + ys) * 2).astype(np.uint8)

        # 5. CRT Scanline & RGB Aperture Grille mask
        crt_mask = np.ones((h, w, 3), dtype=np.float32)
        crt_mask[1::3, :, :] *= 0.62
        crt_mask[:, 0::3, 0] *= 1.12
        crt_mask[:, 1::3, 1] *= 1.12
        crt_mask[:, 2::3, 2] *= 1.12
        # Soft radial CRT vignette
        ny = (np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]) ** 2
        nx = (np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]) ** 2
        vig = np.clip(1.08 - 0.32 * (nx + ny), 0.45, 1.0)[..., None]
        self.crt_mul_u16 = (np.clip(crt_mask * vig, 0.0, 1.2) * 256.0).astype(np.uint16)

        # 6. Animated Galaxy starfield base (pre-rendered cosmic nebula + stars)
        rng = np.random.default_rng(42)
        gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        nebula = np.exp(-((gx + 0.2) ** 2 * 2.5 + (gy - 0.1) ** 2 * 3.0))
        nebula2 = np.exp(-((gx - 0.35) ** 2 * 3.2 + (gy + 0.2) ** 2 * 2.4))
        galaxy = np.zeros((h, w, 3), dtype=np.uint8)
        galaxy[..., 0] = np.clip(28 + nebula * 95 + nebula2 * 60, 0, 255).astype(np.uint8)
        galaxy[..., 1] = np.clip(10 + nebula * 22 + nebula2 * 45, 0, 255).astype(np.uint8)
        galaxy[..., 2] = np.clip(36 + nebula * 75 + nebula2 * 110, 0, 255).astype(np.uint8)

        for _ in range(900):
            sx = int(rng.integers(0, w))
            sy = int(rng.integers(0, h))
            br = int(rng.integers(180, 256))
            galaxy[sy, sx] = (br, br, br)
        for _ in range(110):
            sx = int(rng.integers(0, w))
            sy = int(rng.integers(0, h))
            rad = int(rng.integers(2, 5))
            col = (
                int(rng.integers(170, 255)),
                int(rng.integers(130, 255)),
                255,
            )
            cv2.circle(galaxy, (sx, sy), rad, col, -1, cv2.LINE_AA)
        self.galaxy_bg = galaxy

        # 7. Cyber-Void grid background
        void_bg = np.full((h, w, 3), (18, 10, 14), dtype=np.uint8)
        step = max(32, w // 28)
        void_bg[::step, :] = (55, 32, 18)
        void_bg[:, ::step] = (55, 32, 18)
        self.cyber_void_bg = void_bg

    def resize_caches_if_needed(self, w: int, h: int) -> None:
        if w != self.w or h != self.h:
            self._build_caches(w, h)

    def get_names(self) -> List[str]:
        return [
            "DUAL-TONE",
            "GALAXY",
            "CRT-RETRO",
            "NEON-EDGE",
            "GLITCH-VHS",
            "THERMAL",
            "CARTOON",
            "CYBER-VOID",
            "MATRIX",
            "RAINBOW-WAVE",
            "SKETCH",
            "PIXELATE",
            "SEPIA",
            "CRIMSON",
            "MONO",
            "INVERT",
            "FROST-BLUR",
        ]

    def apply(
        self,
        name: str,
        roi: np.ndarray,
        x: int,
        y: int,
        now: float,
        person_alpha: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        bh, bw = roi.shape[:2]
        if bh < 4 or bw < 4:
            return roi

        if name == "DUAL-TONE":
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            return cv2.LUT(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), self.duotone_lut)

        if name == "MONO":
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            contrast = cv2.LUT(gray, self.mono_lut)
            return cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR)

        if name == "INVERT":
            return cv2.bitwise_not(roi)

        if name == "SEPIA":
            sep = cv2.transform(roi, self.sepia_kernel)
            return np.clip(sep, 0, 255).astype(np.uint8)

        if name == "CRIMSON":
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            b, g, r = cv2.split(roi)
            red_diff = cv2.subtract(r, cv2.max(b, g))
            _, mask_red = cv2.threshold(red_diff, 22, 255, cv2.THRESH_BINARY)
            noir = cv2.cvtColor(cv2.LUT(gray, self.mono_lut), cv2.COLOR_GRAY2BGR)
            vivid = roi.copy()
            vivid[..., 2] = cv2.add(vivid[..., 2], 32)
            cv2.copyTo(vivid, mask_red, noir)
            return noir

        if name == "THERMAL":
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
            return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)

        if name == "PIXELATE":
            block = max(10, min(bw, bh) // 18)
            sw = max(2, bw // block)
            sh = max(2, bh // block)
            small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
            return cv2.resize(small, (bw, bh), interpolation=cv2.INTER_NEAREST)

        if name == "FROST-BLUR":
            sw, sh = max(2, bw // 3), max(2, bh // 3)
            small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
            blur = cv2.GaussianBlur(small, (17, 17), 0)
            up = cv2.resize(blur, (bw, bh), interpolation=cv2.INTER_LINEAR)
            ice = np.empty_like(up)
            ice[:] = (240, 215, 195)
            return cv2.addWeighted(up, 0.84, ice, 0.16, 0)

        if name == "SKETCH":
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            inv = 255 - gray
            sw, sh = max(2, bw // 2), max(2, bh // 2)
            blur_s = cv2.GaussianBlur(cv2.resize(inv, (sw, sh)), (15, 15), 0)
            blur = cv2.resize(blur_s, (bw, bh), interpolation=cv2.INTER_LINEAR)
            sketch = cv2.divide(gray, np.maximum(1, 255 - blur), scale=256)
            return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

        if name == "CARTOON":
            sw, sh = max(4, bw // 2), max(4, bh // 2)
            small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
            color_s = cv2.bilateralFilter(small, 7, 75, 75)
            color = cv2.resize(color_s, (bw, bh), interpolation=cv2.INTER_LINEAR)
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            gray_blur = cv2.medianBlur(gray, 5)
            edges = cv2.adaptiveThreshold(
                gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 7
            )
            return cv2.bitwise_and(color, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))

        if name == "NEON-EDGE":
            sw, sh = max(4, bw // 2), max(4, bh // 2)
            small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 130)
            glow_s = cv2.GaussianBlur(edges, (11, 11), 0)
            edges_full = cv2.resize(edges, (bw, bh), interpolation=cv2.INTER_LINEAR)
            glow_full = cv2.resize(glow_s, (bw, bh), interpolation=cv2.INTER_LINEAR)
            out = np.zeros_like(roi)
            out[..., 0] = cv2.add(edges_full, glow_full)
            out[..., 1] = cv2.addWeighted(edges_full, 0.9, glow_full, 0.45, 0)
            out[..., 2] = (glow_full >> 1)
            return out

        if name == "GLITCH-VHS":
            shift = max(6, bw // 28)
            out = roi.copy()
            if bw > shift * 2:
                out[:, :-shift, 2] = roi[:, shift:, 2]
                out[:, shift:, 0] = roi[:, :-shift, 0]
            # Animated VHS scan tear & horizontal slices
            bar_y = int((now * 210) % max(1, bh - 12))
            bar_h = min(14, bh - bar_y)
            if bar_h > 0 and bw > 16:
                tear = int(math.sin(now * 37.0) * 14)
                out[bar_y : bar_y + bar_h] = np.roll(out[bar_y : bar_y + bar_h], tear, axis=1)
            for _ in range(2):
                sy = random.randint(0, bh - 1)
                out[sy, :, :] = np.clip(out[sy, :, :].astype(np.int16) + 95, 0, 255).astype(np.uint8)
            out[::3, :, :] = (out[::3, :, :].astype(np.uint16) * 205 >> 8).astype(np.uint8)
            return out

        if name == "CRT-RETRO":
            mul_slice = self.crt_mul_u16[y : y + bh, x : x + bw]
            # Subtle warm halation glow
            sw, sh = max(4, bw // 4), max(4, bh // 4)
            halo = cv2.resize(
                cv2.GaussianBlur(cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA), (9, 9), 0),
                (bw, bh),
                interpolation=cv2.INTER_LINEAR,
            )
            blended = cv2.addWeighted(roi, 0.85, halo, 0.25, 0)
            scaled = (blended.astype(np.uint16) * mul_slice) >> 8
            return np.clip(scaled, 0, 255).astype(np.uint8)

        if name == "MATRIX":
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 55, 140)
            out = np.zeros_like(roi)
            pulse = (self.matrix_u8[y : y + bh, x : x + bw] - np.uint8(int(now * 160) & 255))
            shimmer = cv2.addWeighted(gray, 0.82, pulse, 0.14, 0)
            out[..., 1] = cv2.add(shimmer, edges)
            out[..., 0] = (edges >> 2)
            out[..., 2] = (edges >> 3)
            out[::4, :, 1] = (out[::4, :, 1] >> 1)
            return out

        if name == "RAINBOW-WAVE":
            wave = (self.rainbow_u8[y : y + bh, x : x + bw] + np.uint8(int(now * 95) & 255))
            rainbow = cv2.applyColorMap(wave, cv2.COLORMAP_HSV)
            return cv2.addWeighted(roi, 0.38, rainbow, 0.62, 0)

        if name == "GALAXY":
            shift_x = int(now * 32.0) % self.w
            sx1 = (x + shift_x) % self.w
            sx2 = sx1 + bw
            if sx2 <= self.w:
                roi_bg = self.galaxy_bg[y : y + bh, sx1:sx2]
            else:
                part1 = self.galaxy_bg[y : y + bh, sx1:]
                part2 = self.galaxy_bg[y : y + bh, : sx2 - self.w]
                roi_bg = np.hstack((part1, part2))
            if person_alpha is not None:
                mask_fg = person_alpha[y : y + bh, x : x + bw]
                out = roi_bg.copy()
                cv2.copyTo(roi, mask_fg, out)
                return out
            return cv2.addWeighted(roi, 0.55, roi_bg, 0.45, 0)

        if name == "CYBER-VOID":
            roi_bg = self.cyber_void_bg[y : y + bh, x : x + bw]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 140)
            holo = np.zeros_like(roi)
            holo[..., 0] = cv2.add(cv2.multiply(gray, 0.72), edges)
            holo[..., 1] = cv2.add(cv2.multiply(gray, 0.52), cv2.multiply(edges, 0.85))
            holo[..., 2] = cv2.multiply(gray, 0.25)
            if person_alpha is not None:
                mask_fg = person_alpha[y : y + bh, x : x + bw]
                out = roi_bg.copy()
                cv2.copyTo(holo, mask_fg, out)
                return out
            return holo

        return roi


# ---------------------------------------------------------------------------
# Geometry & Physics Particles (Zero Hand Skeleton)
# ---------------------------------------------------------------------------

class GeometryUtils:
    @staticmethod
    def dist(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    @staticmethod
    def is_fist_closed(pts: List[Tuple[int, int]], wrist: Tuple[int, int], threshold: float) -> bool:
        # pts: [thumb(4), index(8), middle(12), ring(16), pinky(20)]
        tips = pts[1:5]
        mean_d = sum(math.hypot(tx - wrist[0], ty - wrist[1]) for tx, ty in tips) / 4.0
        return mean_d < threshold

    @staticmethod
    def is_hand_rotated(thumb: Tuple[int, int], index: Tuple[int, int]) -> bool:
        dx = index[0] - thumb[0]
        dy = index[1] - thumb[1]
        return (dy > 28) or (abs(dx) > abs(dy) * 1.15)

    @staticmethod
    def sort_quad_clean(pts: List[Tuple[int, int]]) -> np.ndarray:
        arr = np.array(pts, dtype=np.float32)
        x_sorted = arr[np.argsort(arr[:, 0])]
        left = x_sorted[:2][np.argsort(x_sorted[:2, 1])]
        right = x_sorted[2:][np.argsort(x_sorted[2:, 1])]
        return np.array([left[0], right[0], right[1], left[1]], dtype=np.int32)

    @staticmethod
    def sort_quad_bowtie(pts: List[Tuple[int, int]]) -> np.ndarray:
        arr = np.array(pts, dtype=np.float32)
        x_sorted = arr[np.argsort(arr[:, 0])]
        left = x_sorted[:2][np.argsort(x_sorted[:2, 1])]
        right = x_sorted[2:][np.argsort(x_sorted[2:, 1])]
        return np.array([left[0], right[1], right[0], left[1]], dtype=np.int32)


class ParticleSystem:
    """Delta-time physical glowing sparks along portal perimeters (120 FPS smooth)."""

    def __init__(self, max_particles: int = 90):
        self.max_particles = max_particles
        self.particles: List[List[float]] = []  # [x, y, vx, vy, life, max_life, size, hue_idx]

    def clear(self) -> None:
        self.particles.clear()

    def spawn_along_poly(self, poly: np.ndarray, count: int = 4) -> None:
        if len(poly) < 3 or len(self.particles) >= self.max_particles:
            return
        n = len(poly)
        for _ in range(count):
            if len(self.particles) >= self.max_particles:
                break
            idx = random.randrange(n)
            p1 = poly[idx]
            p2 = poly[(idx + 1) % n]
            t = random.random()
            px = float(p1[0] * t + p2[0] * (1.0 - t)) + random.uniform(-4.0, 4.0)
            py = float(p1[1] * t + p2[1] * (1.0 - t)) + random.uniform(-4.0, 4.0)
            angle = random.uniform(0, math.tau)
            speed = random.uniform(22.0, 75.0)
            life = random.uniform(0.22, 0.48)
            size = random.uniform(1.5, 3.6)
            hue = random.randint(0, 1)
            self.particles.append([px, py, math.cos(angle) * speed, math.sin(angle) * speed, life, life, size, hue])

    def update_and_draw(self, frame: np.ndarray, dt: float, accent_bgr: Tuple[int, int, int]) -> None:
        if not self.particles:
            return
        alive: List[List[float]] = []
        h, w = frame.shape[:2]
        for p in self.particles:
            p[4] -= dt
            if p[4] <= 0.0:
                continue
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[2] *= 0.94
            p[3] *= 0.94
            ix, iy = int(p[0]), int(p[1])
            if 2 <= ix < w - 2 and 2 <= iy < h - 2:
                frac = p[4] / p[5]
                rad = max(1, int(round(p[6] * frac)))
                if p[7] == 0:
                    col = (
                        int(accent_bgr[0] * frac),
                        int(accent_bgr[1] * frac),
                        int(accent_bgr[2] * frac),
                    )
                else:
                    v = int(255 * frac)
                    col = (v, v, v)
                cv2.circle(frame, (ix, iy), rad, col, -1, cv2.LINE_AA)
            alive.append(p)
        self.particles = alive


# ---------------------------------------------------------------------------
# Async Capture & Vision Workers
# ---------------------------------------------------------------------------

@dataclass
class FramePacket:
    frame_id: int
    timestamp: float
    bgr_hd: np.ndarray
    rgb_vision: np.ndarray
    cam_fps: float


@dataclass
class VisionPacket:
    frame_id: int
    timestamp: float
    hands: List[List[Tuple[float, float]]] = field(default_factory=list)  # Each: 6 norm pts [4,8,12,16,20,0]
    person_alpha_small: Optional[np.ndarray] = None
    vision_fps: float = 0.0


class CaptureWorker:
    """Dedicated camera capture thread pushing latest aspect-covered HD frames."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._latest: Optional[FramePacket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.error: Optional[str] = None

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        # Prefer MSMF on Windows (stable 720p@30+ without YUY2 USB bottleneck)
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(self.cfg.cam_index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.capture_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.capture_height)
            cap.set(cv2.CAP_PROP_FPS, self.cfg.capture_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, _ = cap.read()
            if ret:
                return cap
            cap.release()
        return None

    def start(self) -> bool:
        self.cap = self._open_camera()
        if self.cap is None:
            self.error = "Kamera tidak terdeteksi atau sedang dipakai aplikasi lain."
            return False
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="CaptureWorker", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def get_latest(self) -> Optional[FramePacket]:
        with self._lock:
            return self._latest

    @staticmethod
    def _aspect_cover(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        fh, fw = frame.shape[:2]
        if fw == target_w and fh == target_h:
            return frame
        scale = max(target_w / fw, target_h / fh)
        nw = int(round(fw * scale))
        nh = int(round(fh * scale))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = max(0, (nw - target_w) // 2)
        y0 = max(0, (nh - target_h) // 2)
        return resized[y0 : y0 + target_h, x0 : x0 + target_w]

    def _loop(self) -> None:
        frame_id = 0
        ema_fps = 30.0
        last_t = time.perf_counter()
        assert self.cap is not None

        while self._running:
            ret, raw = self.cap.read()
            if not ret or raw is None:
                time.sleep(0.002)
                continue

            now = time.perf_counter()
            dt = max(1e-4, now - last_t)
            last_t = now
            inst_fps = 1.0 / dt
            if inst_fps < 240.0:
                ema_fps = ema_fps * 0.88 + inst_fps * 0.12

            flipped = cv2.flip(raw, 1)
            # Keep HD camera frame cleanly cropped to render aspect ratio
            hd_w = self.cfg.capture_width
            hd_h = int(round(hd_w * (self.cfg.render_height / self.cfg.render_width)))
            hd_frame = self._aspect_cover(flipped, hd_w, hd_h)

            vis_bgr = cv2.resize(
                hd_frame,
                (self.cfg.vision_width, self.cfg.vision_height),
                interpolation=cv2.INTER_AREA,
            )
            vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)

            frame_id += 1
            pkt = FramePacket(
                frame_id=frame_id,
                timestamp=now,
                bgr_hd=hd_frame,
                rgb_vision=vis_rgb,
                cam_fps=ema_fps,
            )
            with self._lock:
                self._latest = pkt


class VisionWorker:
    """Dedicated MediaPipe AI thread running HandLandmarker + conditional ImageSegmenter."""

    def __init__(self, cfg: PipelineConfig, capture: CaptureWorker):
        self.cfg = cfg
        self.capture = capture
        self._lock = threading.Lock()
        self._latest = VisionPacket(frame_id=0, timestamp=0.0)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._need_segmentation = False

        self._use_tasks = False
        self._landmarker = None
        self._solutions_hands = None
        self._segmenter = None
        self._init_models()

    def _init_models(self) -> None:
        task_path = BASE_DIR / "hand_landmarker.task"
        seg_path = BASE_DIR / "selfie_segmenter.tflite"
        ensure_model_file(task_path, HAND_MODEL_URL)
        ensure_model_file(seg_path, SELFIE_MODEL_URL)

        if task_path.exists() and hasattr(mp, "tasks"):
            BaseOptions = mp.tasks.BaseOptions
            HandLandmarker = mp.tasks.vision.HandLandmarker
            HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            opts = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(task_path)),
                running_mode=RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.65,
                min_hand_presence_confidence=0.65,
                min_tracking_confidence=0.65,
            )
            self._landmarker = HandLandmarker.create_from_options(opts)
            self._use_tasks = True
        else:
            self._solutions_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=0,
                min_detection_confidence=0.65,
                min_tracking_confidence=0.65,
            )

        if seg_path.exists() and hasattr(mp, "tasks"):
            try:
                BaseOptions = mp.tasks.BaseOptions
                ImageSegmenter = mp.tasks.vision.ImageSegmenter
                ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
                RunningMode = mp.tasks.vision.RunningMode

                seg_opts = ImageSegmenterOptions(
                    base_options=BaseOptions(model_asset_path=str(seg_path)),
                    running_mode=RunningMode.VIDEO,
                    output_category_mask=False,
                    output_confidence_masks=True,
                )
                self._segmenter = ImageSegmenter.create_from_options(seg_opts)
            except Exception:
                self._segmenter = None

    def set_segmentation_needed(self, needed: bool) -> None:
        self._need_segmentation = needed

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="VisionWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._landmarker is not None:
            self._landmarker.close()
        if self._solutions_hands is not None:
            self._solutions_hands.close()
        if self._segmenter is not None:
            self._segmenter.close()

    def get_latest(self) -> VisionPacket:
        with self._lock:
            return self._latest

    @staticmethod
    def _extract_key_pts(lm_list) -> List[Tuple[float, float]]:
        # [thumb(4), index(8), middle(12), ring(16), pinky(20), wrist(0)]
        return [(float(lm_list[i].x), float(lm_list[i].y)) for i in (4, 8, 12, 16, 20, 0)]

    def _loop(self) -> None:
        last_frame_id = -1
        last_ts_ms = 0
        ema_fps = 40.0
        last_t = time.perf_counter()

        while self._running:
            pkt = self.capture.get_latest()
            if pkt is None or pkt.frame_id == last_frame_id:
                time.sleep(0.001)
                continue
            last_frame_id = pkt.frame_id

            now = time.perf_counter()
            ts_ms = max(last_ts_ms + 1, int(now * 1000.0))
            last_ts_ms = ts_ms

            hands_pts: List[List[Tuple[float, float]]] = []
            person_alpha_small: Optional[np.ndarray] = None

            if self._use_tasks and self._landmarker is not None:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=pkt.rgb_vision)
                res = self._landmarker.detect_for_video(mp_img, ts_ms)
                if res.hand_landmarks:
                    for hand_lm in res.hand_landmarks:
                        hands_pts.append(self._extract_key_pts(hand_lm))
            elif self._solutions_hands is not None:
                res = self._solutions_hands.process(pkt.rgb_vision)
                if res.multi_hand_landmarks:
                    for hand_lm in res.multi_hand_landmarks:
                        hands_pts.append(self._extract_key_pts(hand_lm.landmark))

            # Sort left-to-right by wrist x to keep hand indices stable across frames
            if len(hands_pts) == 2:
                hands_pts.sort(key=lambda pts: pts[5][0])

            if self._need_segmentation and self._segmenter is not None:
                seg_rgb = cv2.resize(
                    pkt.rgb_vision,
                    (self.cfg.seg_width, self.cfg.seg_height),
                    interpolation=cv2.INTER_AREA,
                )
                seg_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=seg_rgb)
                seg_res = self._segmenter.segment_for_video(seg_mp, ts_ms)
                if seg_res.confidence_masks:
                    raw_mask = seg_res.confidence_masks[0].numpy_view()
                    # Fast uint8 person mask with gentle edge blur for clean silhouette
                    person_alpha_small = ((raw_mask > 0.45).astype(np.uint8) * 255)

            done_t = time.perf_counter()
            dt = max(1e-4, done_t - last_t)
            last_t = done_t
            inst_fps = 1.0 / dt
            if inst_fps < 240.0:
                ema_fps = ema_fps * 0.85 + inst_fps * 0.15

            v_pkt = VisionPacket(
                frame_id=pkt.frame_id,
                timestamp=done_t,
                hands=hands_pts,
                person_alpha_small=person_alpha_small,
                vision_fps=ema_fps,
            )
            with self._lock:
                self._latest = v_pkt


# ---------------------------------------------------------------------------
# RetroLens Render Engine & Minimalist Glassmorphic HUD
# ---------------------------------------------------------------------------

class RetroLensEngine:
    """High-FPS render engine, portal compositor, gesture state machine & clean HUD."""

    WINDOW_NAME = "RetroLens HD"

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.filter_bank = FilterBank(cfg.render_width, cfg.render_height)
        self.filter_names = self.filter_bank.get_names()
        self.active_filter_idx = 0

        self.is_3d_mode = False
        self.is_locked = False
        self.show_hud = True
        self.show_particles = True
        self.sharpen_video = True
        self.fullscreen = cfg.fullscreen

        # Smooth One-Euro Trackers (hand 0 + hand 1, 6 pts each)
        self.trackers = [
            PointSmootherBank(6, cfg.euro_min_cutoff, cfg.euro_beta, cfg.euro_d_cutoff),
            PointSmootherBank(6, cfg.euro_min_cutoff, cfg.euro_beta, cfg.euro_d_cutoff),
        ]
        self.particles = ParticleSystem(max_particles=85)

        # Locked portal cache
        self.locked_polys: List[Tuple[np.ndarray, str]] = []
        self.locked_mode_label: str = "LOCKED"

        # Gesture state timers
        self._last_vision_id = -1
        self._pinch_start: Optional[float] = None
        self._fist_start: Optional[float] = None
        self._last_filter_switch = 0.0
        self._last_mode_toggle = 0.0

        # Smooth portal presence fade (0.0 -> 1.0)
        self._portal_alpha = 0.0
        self._toast_text = ""
        self._toast_until = 0.0
        self._flash_until = 0.0
        self._cached_person_alpha: Optional[np.ndarray] = None
        self._last_seg_ts = -1.0
        self._cached_cam_id: int = -1
        self._cached_sharpen_state: bool = self.sharpen_video
        self._cached_rw_rh: Tuple[int, int] = (0, 0)
        self._cached_base: Optional[np.ndarray] = None
        self._canvas: Optional[np.ndarray] = None

        # Preallocated sharpen kernel (light HD clarity boost)
        self._sharpen_kernel = np.array(
            [[0.0, -0.25, 0.0], [-0.25, 2.0, -0.25], [0.0, -0.25, 0.0]],
            dtype=np.float32,
        )

    @property
    def current_filter(self) -> str:
        return self.filter_names[self.active_filter_idx]

    @property
    def next_filter(self) -> str:
        return self.filter_names[(self.active_filter_idx + 1) % len(self.filter_names)]

    def cycle_filter(self, step: int = 1) -> None:
        self.active_filter_idx = (self.active_filter_idx + step) % len(self.filter_names)
        self.show_toast(f"FILTER: {self.current_filter}")

    def toggle_mode(self) -> None:
        self.is_3d_mode = not self.is_3d_mode
        mode = "3D SPLIT" if self.is_3d_mode else "2D PORTAL"
        self.show_toast(f"MODE: {mode}")

    def show_toast(self, text: str, duration: float = 1.35) -> None:
        self._toast_text = text
        self._toast_until = time.perf_counter() + duration

    def needs_segmentation(self) -> bool:
        if self.current_filter in FilterBank.SEGMENTATION_FILTERS:
            return True
        if self.is_3d_mode and self.next_filter in FilterBank.SEGMENTATION_FILTERS:
            return True
        return False

    def _accent_for_filter(self, name: str) -> Tuple[int, int, int]:
        accents = {
            "DUAL-TONE": (220, 110, 255),
            "GALAXY": (255, 190, 90),
            "CRT-RETRO": (110, 255, 170),
            "NEON-EDGE": (255, 240, 60),
            "GLITCH-VHS": (90, 120, 255),
            "THERMAL": (70, 170, 255),
            "CARTOON": (100, 235, 255),
            "CYBER-VOID": (255, 210, 80),
            "MATRIX": (90, 255, 120),
            "RAINBOW-WAVE": (255, 160, 220),
            "CRIMSON": (80, 75, 255),
        }
        return accents.get(name, (255, 230, 130))

    @staticmethod
    def _blend_hud_box(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.62) -> None:
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return
        roi = frame[y1:y2, x1:x2]
        dark = np.empty_like(roi)
        dark[:] = (16, 18, 24)
        cv2.addWeighted(dark, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), (85, 95, 115), 1, cv2.LINE_AA)

    def _render_portal(
        self,
        frame: np.ndarray,
        poly: np.ndarray,
        filter_name: str,
        now: float,
        alpha_scale: float,
        person_alpha: Optional[np.ndarray],
    ) -> None:
        h, w = frame.shape[:2]
        x, y, bw, bh = cv2.boundingRect(poly)
        pad = 4
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + bw + pad)
        y2 = min(h, y + bh + pad)
        rw, rh = x2 - x1, y2 - y1
        if rw < 14 or rh < 14:
            return

        roi = frame[y1:y2, x1:x2]
        filtered = self.filter_bank.apply(filter_name, roi, x1, y1, now, person_alpha)

        # Ultra-fast SIMD mask compositing (3px LINE_AA border covers outer seam seamlessly)
        mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(mask, [poly - [x1, y1]], 255)
        if alpha_scale >= 0.985:
            cv2.copyTo(filtered, mask, roi)
        else:
            blended_roi = roi.copy()
            cv2.copyTo(filtered, mask, blended_roi)
            cv2.addWeighted(blended_roi, alpha_scale, roi, 1.0 - alpha_scale, 0.0, dst=roi)

        # Sleek luminous dual-rim portal border (NO hand skeleton!)
        accent = self._accent_for_filter(filter_name)
        cv2.polylines(frame, [poly], True, accent, 3, cv2.LINE_AA)
        cv2.polylines(frame, [poly], True, (245, 250, 255), 1, cv2.LINE_AA)

        # Minimalist futuristic corner reticle nodes ONLY on active portal vertices
        for vx, vy in poly:
            cv2.circle(frame, (int(vx), int(vy)), 5, accent, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(vx), int(vy)), 7, (255, 255, 255), 1, cv2.LINE_AA)

        if self.show_particles:
            self.particles.spawn_along_poly(poly, count=2)

    def _process_gestures(self, v_pkt: VisionPacket, now: float, w: int, h: int) -> None:
        if v_pkt.frame_id == self._last_vision_id:
            return
        self._last_vision_id = v_pkt.frame_id

        if v_pkt.person_alpha_small is not None and v_pkt.timestamp != self._last_seg_ts:
            self._last_seg_ts = v_pkt.timestamp
            self._cached_person_alpha = cv2.resize(
                v_pkt.person_alpha_small, (w, h), interpolation=cv2.INTER_LINEAR
            )

        n_hands = len(v_pkt.hands)
        if n_hands == 0:
            self.trackers[0].reset()
            self.trackers[1].reset()
            self._pinch_start = None
            self._fist_start = None
            return

        for idx in range(2):
            if idx < n_hands:
                self.trackers[idx].ingest(v_pkt.hands[idx], v_pkt.timestamp)
            else:
                self.trackers[idx].reset()

        pinch_px = self.cfg.pinch_threshold_ratio * w
        touch_px = self.cfg.index_touch_ratio * w
        fist_px = self.cfg.fist_threshold_ratio * w

        pinch_active = False
        fist_count = 0

        # Evaluate gestures using raw normalized->pixel points for responsiveness
        hand_px_list: List[List[Tuple[int, int]]] = []
        for hand_norm in v_pkt.hands:
            pts = [(int(px * w), int(py * h)) for px, py in hand_norm]
            hand_px_list.append(pts)
            # Thumb(0) + Pinky(4) pinch
            if GeometryUtils.dist(pts[0], pts[4]) < pinch_px:
                pinch_active = True
            # Closed fist check (excluding thumb)
            if GeometryUtils.is_fist_closed(pts[:5], pts[5], fist_px):
                fist_count += 1

        # Two index tips touching (index 1 on both hands)
        if len(hand_px_list) == 2:
            if GeometryUtils.dist(hand_px_list[0][1], hand_px_list[1][1]) < touch_px:
                pinch_active = True

        # Debounced filter cycle
        if pinch_active:
            if self._pinch_start is None:
                self._pinch_start = now
            elif (now - self._pinch_start >= self.cfg.pinch_hold_sec) and (
                now - self._last_filter_switch >= self.cfg.filter_cooldown_sec
            ):
                self.cycle_filter(1)
                self._last_filter_switch = now
                self._pinch_start = now + 999.0  # Require release before next trigger
        else:
            self._pinch_start = None

        # Debounced 2D / 3D Dual Fist toggle
        if fist_count == 2:
            if self._fist_start is None:
                self._fist_start = now
            elif (now - self._fist_start >= self.cfg.fist_hold_sec) and (
                now - self._last_mode_toggle >= self.cfg.mode_cooldown_sec
            ):
                self.toggle_mode()
                self._last_mode_toggle = now
                self._fist_start = now + 999.0
        else:
            self._fist_start = None

    def render_frame(
        self,
        cam_pkt: Optional[FramePacket],
        v_pkt: VisionPacket,
        now: float,
        dt: float,
        render_fps: float,
    ) -> np.ndarray:
        rw, rh = self.cfg.render_width, self.cfg.render_height
        self.filter_bank.resize_caches_if_needed(rw, rh)

        if cam_pkt is None:
            canvas = np.full((rh, rw, 3), (14, 16, 22), dtype=np.uint8)
            cv2.putText(
                canvas,
                "Initializing RetroLens HD Camera...",
                (rw // 2 - 260, rh // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (210, 225, 245),
                2,
                cv2.LINE_AA,
            )
            return canvas

        # Rebuild upscaled + sharpened base image ONLY when a fresh camera frame arrives
        if (
            self._cached_base is None
            or self._cached_cam_id != cam_pkt.frame_id
            or self._cached_sharpen_state != self.sharpen_video
            or self._cached_rw_rh != (rw, rh)
        ):
            src = cam_pkt.bgr_hd
            if self.sharpen_video:
                src = cv2.filter2D(src, -1, self._sharpen_kernel)
            if src.shape[1] != rw or src.shape[0] != rh:
                self._cached_base = cv2.resize(src, (rw, rh), interpolation=cv2.INTER_LINEAR)
            else:
                self._cached_base = src.copy()
            self._cached_cam_id = cam_pkt.frame_id
            self._cached_sharpen_state = self.sharpen_video
            self._cached_rw_rh = (rw, rh)

        if self._canvas is None or self._canvas.shape[:2] != (rh, rw):
            self._canvas = np.empty((rh, rw, 3), dtype=np.uint8)
        np.copyto(self._canvas, self._cached_base)
        canvas = self._canvas

        self._process_gestures(v_pkt, now, rw, rh)

        person_alpha = self._cached_person_alpha if self.needs_segmentation() else None
        mode_label = "2D PORTAL"
        portals_to_draw: List[Tuple[np.ndarray, str]] = []

        if self.is_locked and self.locked_polys:
            portals_to_draw = self.locked_polys
            mode_label = self.locked_mode_label
            self._portal_alpha = min(1.0, self._portal_alpha + dt * 8.0)
        else:
            active_hands = [t for t in self.trackers if t.active]
            if active_hands:
                self._portal_alpha = min(1.0, self._portal_alpha + dt * 7.5)
                sampled = [t.sample(now, self.cfg.max_extrapolate_sec, rw, rh) for t in active_hands]

                if self.is_3d_mode:
                    mode_label = "3D SPLIT"
                    if len(sampled) == 2:
                        t1, t2 = sampled[0], sampled[1]
                        p1 = np.array([t1[0], t1[1], t1[2], t2[2], t2[1], t2[0]], dtype=np.int32)
                        p2 = np.array([t1[2], t1[3], t1[4], t2[4], t2[3], t2[2]], dtype=np.int32)
                        portals_to_draw.append((p1, self.current_filter))
                        portals_to_draw.append((p2, self.next_filter))
                    else:
                        t1 = sampled[0]
                        p1 = np.array([t1[0], t1[1], t1[2], t1[3], t1[4]], dtype=np.int32)
                        portals_to_draw.append((p1, self.current_filter))
                else:
                    if len(sampled) == 2:
                        corners = [sampled[0][0], sampled[0][1], sampled[1][0], sampled[1][1]]
                        if GeometryUtils.is_hand_rotated(corners[0], corners[1]) or GeometryUtils.is_hand_rotated(
                            corners[2], corners[3]
                        ):
                            quad = GeometryUtils.sort_quad_bowtie(corners)
                            mode_label = "2D BOWTIE"
                        else:
                            quad = GeometryUtils.sort_quad_clean(corners)
                            mode_label = "2D PORTAL"
                        portals_to_draw.append((quad, self.current_filter))
                    else:
                        t1 = sampled[0]
                        quad = GeometryUtils.sort_quad_clean([t1[0], t1[1], t1[2], t1[4]])
                        mode_label = "SOLO PORTAL"
                        portals_to_draw.append((quad, self.current_filter))
            else:
                self._portal_alpha = max(0.0, self._portal_alpha - dt * 6.5)

        if portals_to_draw:
            self.locked_polys = [(p.copy(), fn) for p, fn in portals_to_draw]
            self.locked_mode_label = f"LOCKED ({mode_label})"
            for poly, fn in portals_to_draw:
                self._render_portal(canvas, poly, fn, now, self._portal_alpha, person_alpha)

        if self.show_particles:
            self.particles.update_and_draw(canvas, dt, self._accent_for_filter(self.current_filter))

        # Camera shutter flash effect on screenshot
        if now < self._flash_until:
            flash_a = (self._flash_until - now) / 0.16
            white = np.full_like(canvas, 255)
            cv2.addWeighted(white, min(0.65, flash_a), canvas, 1.0 - min(0.65, flash_a), 0.0, dst=canvas)

        if self.show_hud:
            self._draw_hud(
                canvas,
                mode_label=mode_label,
                render_fps=render_fps,
                cam_fps=cam_pkt.cam_fps,
                vision_fps=v_pkt.vision_fps,
                now=now,
            )
        return canvas

    def _draw_hud(
        self,
        frame: np.ndarray,
        mode_label: str,
        render_fps: float,
        cam_fps: float,
        vision_fps: float,
        now: float,
    ) -> None:
        h, w = frame.shape[:2]
        accent = self._accent_for_filter(self.current_filter)

        # Top-Left Compact Glassmorphic Status Card
        box_w = min(490, w - 40)
        box_h = 92
        self._blend_hud_box(frame, 20, 18, 20 + box_w, 18 + box_h, alpha=0.62)

        target_lbl = f"{self.cfg.target_fps}Hz" if self.cfg.target_fps > 0 else "MAX"
        perf_str = f"RETROLENS HD   |   {int(round(render_fps))} FPS ({target_lbl})   CAM {int(round(cam_fps))}   AI {int(round(vision_fps))}"
        cv2.putText(frame, perf_str, (34, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (170, 225, 255), 1, cv2.LINE_AA)

        filter_line = f"FILTER: {self.current_filter}"
        if self.is_3d_mode:
            filter_line += f"  +  {self.next_filter}"
        cv2.putText(frame, filter_line, (34, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (250, 252, 255), 2, cv2.LINE_AA)

        mode_str = f"MODE: {mode_label}   [{'LOCKED' if self.is_locked else 'LIVE'}]"
        cv2.putText(frame, mode_str, (34, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.48, accent, 1, cv2.LINE_AA)

        # Top-Center Transient Toast Notification
        if now < self._toast_until and self._toast_text:
            (tw, th), _ = cv2.getTextSize(self._toast_text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            tx1 = w // 2 - tw // 2 - 22
            tx2 = w // 2 + tw // 2 + 22
            ty1, ty2 = 22, 22 + th + 24
            self._blend_hud_box(frame, tx1, ty1, tx2, ty2, alpha=0.72)
            cv2.putText(
                frame,
                self._toast_text,
                (w // 2 - tw // 2, ty1 + th + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                accent,
                2,
                cv2.LINE_AA,
            )

        # Bottom Minimalist Control Dock
        hint = "[F/F11] Fullscreen  [R] 720p/1080p  [C] 2D/3D  [N/P] Filter  [L] Lock  [T] 60/120Hz  [E] Sparks  [K] Sharp  [S] Snap  [H] HUD  [Q] Quit"
        (hw, hh), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        bx1 = max(16, w // 2 - hw // 2 - 18)
        bx2 = min(w - 16, w // 2 + hw // 2 + 18)
        by1 = h - 44
        by2 = h - 14
        self._blend_hud_box(frame, bx1, by1, bx2, by2, alpha=0.55)
        cv2.putText(
            frame,
            hint,
            (w // 2 - hw // 2, by2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (215, 225, 240),
            1,
            cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# Main Application Loop (Precision Frame Pacing + Fullscreen Controls)
# ---------------------------------------------------------------------------

def apply_window_mode(window_name: str, fullscreen: bool, win_w: int, win_h: int) -> None:
    if fullscreen:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, win_w, win_h)


def save_screenshot(frame: np.ndarray) -> Path:
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CAPTURE_DIR / f"retrolens_{int(time.time())}.png"
    cv2.imwrite(str(out_path), frame)
    return out_path


def main() -> None:
    screen_w, screen_h = enable_windows_precision()
    cv2.ocl.setUseOpenCL(True)

    cfg = PipelineConfig(
        render_width=1280,
        render_height=720,
        fhd_width=min(1920, screen_w),
        fhd_height=min(1080, screen_h),
        windowed_width=min(1280, screen_w),
        windowed_height=min(720, screen_h),
        fullscreen=True,
        target_fps=120,
    )

    capture = CaptureWorker(cfg)
    if not capture.start():
        print(f"[ERROR] {capture.error}")
        disable_windows_precision()
        return

    vision = VisionWorker(cfg, capture)
    vision.start()

    engine = RetroLensEngine(cfg)
    cv2.namedWindow(engine.WINDOW_NAME, cv2.WINDOW_NORMAL)
    apply_window_mode(engine.WINDOW_NAME, cfg.fullscreen, cfg.windowed_width, cfg.windowed_height)

    fps_cycles = [120, 60, 0]
    fps_idx = 0

    ema_render_fps = float(cfg.target_fps)
    last_frame_t = time.perf_counter()

    try:
        while True:
            loop_start = time.perf_counter()
            dt = max(1e-4, min(0.1, loop_start - last_frame_t))
            last_frame_t = loop_start

            vision.set_segmentation_needed(engine.needs_segmentation())
            cam_pkt = capture.get_latest()
            v_pkt = vision.get_latest()

            frame_out = engine.render_frame(cam_pkt, v_pkt, loop_start, dt, ema_render_fps)
            cv2.imshow(engine.WINDOW_NAME, frame_out)

            # Extended key polling supports F11 & Arrow keys cleanly
            raw_key = cv2.waitKeyEx(1)
            if raw_key != -1:
                ascii_key = raw_key & 0xFF
                # Exit on Q or ESC
                if ascii_key in (ord("q"), ord("Q"), 27):
                    break
                # Toggle Fullscreen on F or F11 (Windows VK_F11 = 0x7A0000, Linux/X11 = 0xFFC8)
                elif ascii_key in (ord("f"), ord("F")) or raw_key in (0x7A0000, 0xFFC8, 65480):
                    engine.fullscreen = not engine.fullscreen
                    apply_window_mode(engine.WINDOW_NAME, engine.fullscreen, cfg.windowed_width, cfg.windowed_height)
                    engine.show_toast("FULLSCREEN" if engine.fullscreen else "WINDOWED HD")
                # Toggle Render Resolution (720p 120FPS HD <-> 1080p FHD)
                elif ascii_key in (ord("r"), ord("R")):
                    if cfg.render_width == 1280:
                        cfg.render_width, cfg.render_height = cfg.fhd_width, cfg.fhd_height
                        engine.show_toast(f"RES: {cfg.render_width}x{cfg.render_height} FHD")
                    else:
                        cfg.render_width, cfg.render_height = 1280, 720
                        engine.show_toast("RES: 1280x720 HD (120FPS)")
                # Toggle 2D / 3D Split Mode
                elif ascii_key in (ord("c"), ord("C")):
                    engine.toggle_mode()
                # Next filter (N / Right Arrow / Space)
                elif ascii_key in (ord("n"), ord("N"), 32) or raw_key in (0x270000, 65363):
                    engine.cycle_filter(1)
                # Prev filter (P / Left Arrow)
                elif ascii_key in (ord("p"), ord("P")) or raw_key in (0x250000, 65361):
                    engine.cycle_filter(-1)
                # Lock / Unlock portal in mid-air
                elif ascii_key in (ord("l"), ord("L")):
                    engine.is_locked = not engine.is_locked
                    engine.show_toast("PORTAL LOCKED" if engine.is_locked else "PORTAL LIVE")
                # Cycle Target FPS (120 -> 60 -> MAX)
                elif ascii_key in (ord("t"), ord("T")):
                    fps_idx = (fps_idx + 1) % len(fps_cycles)
                    cfg.target_fps = fps_cycles[fps_idx]
                    engine.show_toast(f"TARGET: {cfg.target_fps} FPS" if cfg.target_fps > 0 else "TARGET: UNLOCKED")
                # Toggle Spark Particles
                elif ascii_key in (ord("e"), ord("E")):
                    engine.show_particles = not engine.show_particles
                    if not engine.show_particles:
                        engine.particles.clear()
                    engine.show_toast("SPARKS ON" if engine.show_particles else "SPARKS OFF")
                # Toggle HD Clarity Sharpening
                elif ascii_key in (ord("k"), ord("K")):
                    engine.sharpen_video = not engine.sharpen_video
                    engine.show_toast("HD SHARPEN ON" if engine.sharpen_video else "HD SHARPEN OFF")
                # Toggle HUD
                elif ascii_key in (ord("h"), ord("H")):
                    engine.show_hud = not engine.show_hud
                # Save Screenshot
                elif ascii_key in (ord("s"), ord("S")):
                    saved = save_screenshot(frame_out)
                    engine._flash_until = time.perf_counter() + 0.16
                    engine.show_toast(f"SAVED: {saved.name}")

            # Check if window closed via 'X' button in windowed mode
            if cv2.getWindowProperty(engine.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            # Precision hybrid sleep + spin-wait to lock smoothly at 60 / 120 FPS
            if cfg.target_fps > 0:
                target_dt = 1.0 / cfg.target_fps
                elapsed = time.perf_counter() - loop_start
                rem = target_dt - elapsed
                if rem > 0.002:
                    time.sleep(rem - 0.0015)
                while (time.perf_counter() - loop_start) < target_dt:
                    pass

            frame_total_dt = max(1e-4, time.perf_counter() - loop_start)
            inst_fps = 1.0 / frame_total_dt
            ema_render_fps = ema_render_fps * 0.90 + inst_fps * 0.10
    finally:
        vision.stop()
        capture.stop()
        cv2.destroyAllWindows()
        disable_windows_precision()


if __name__ == "__main__":
    main()
