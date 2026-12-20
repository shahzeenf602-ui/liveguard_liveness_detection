"""
MODULE 4 - VIDEO ANALYSIS (passive checks)

Job:    look at the video itself (not the user's actions) for signs that it is
        a replay, a frozen feed, an edited clip or a photo of a screen.
Input:  every frame + the face box + number of faces.
Output: a list of "indicators". Each indicator is a dictionary:
            {name, kind, value, limit, flagged, weight, strong, explanation}

Two families of checks, as in the proposal:
    TEMPORAL   (compare frames over time): frozen frames, scene cuts / jumps,
                                           face lost, second face.
    FRAME-LEVEL(look inside one frame):    blur, glare, moire (screen pattern).

These are simple indicators, not a deepfake detector. Each one can be fooled,
which is why they only add points to a risk score.

Only OpenCV and numpy are used.
"""

import numpy as np
import cv2

from . import config

FACE_PATCH = 128     # the face region is resized to 128x128 before measuring


def frame_difference(gray_a, gray_b):
    """Average absolute change per pixel between two small grayscale frames."""
    return float(np.mean(cv2.absdiff(gray_a, gray_b)))


def sharpness(face_gray):
    """Variance of the Laplacian. The Laplacian responds to edges; a sharp
    image has strong edges (high variance), a blurry one does not."""
    return float(cv2.Laplacian(face_gray, cv2.CV_64F).var())


def glare_ratio(face_gray):
    """Fraction of face pixels that are almost pure white (reflections from a
    phone screen or glossy printed photo)."""
    return float(np.mean(face_gray >= 250))


def moire_peak(face_gray):
    """Look for a strong REPEATING pattern using the 2-D Fourier transform.

    A screen is a grid of pixels. Filming a screen with a camera creates
    regular stripes (moire). A natural face has no regular stripes. In the
    frequency picture (FFT) a repeating pattern appears as one bright isolated
    dot, so we measure: brightest high-frequency value / typical value.
    """
    size = face_gray.shape[0]
    half = size // 2
    window = np.outer(np.hanning(size), np.hanning(size))      # soften borders
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(face_gray.astype(np.float64) * window)))

    # distance of every FFT cell from the centre (centre = low frequency)
    ys, xs = np.indices(spectrum.shape)
    radius = np.sqrt((ys - half) ** 2 + (xs - half) ** 2).astype(int)

    # Natural pictures always have more energy at low frequency, so first
    # divide every cell by the average of its own ring. After this a normal
    # picture is "flat" and only a real repeating pattern stands out.
    ring_sum = np.bincount(radius.ravel(), weights=spectrum.ravel())
    ring_count = np.bincount(radius.ravel())
    ring_mean = ring_sum / np.maximum(ring_count, 1)
    flat = spectrum / np.maximum(ring_mean[radius], 1e-9)

    # keep middle/high frequencies, and skip the horizontal and vertical axes
    # (ordinary straight edges put their energy there)
    keep = (radius > size * 0.15) & (radius < size * 0.48)
    keep &= (np.abs(ys - half) > 2) & (np.abs(xs - half) > 2)
    return float(flat[keep].max())


class VideoAnalyzer:
    """Collects measurements during the session, then summarises them."""

    def __init__(self):
        self.previous_gray = None
        self.previous_center = None
        self.frame_number = 0

        self.diffs = []          # frame-to-frame change
        self.cut_events = 0      # scene cuts / face jumps
        self.face_counts = []    # faces seen in each frame
        self.sharp_values = []
        self.glare_values = []
        self.moire_values = []

    def update(self, frame, box, face_count):
        """Measure one frame. Returns the per-frame numbers (for the report)."""
        self.frame_number += 1
        self.face_counts.append(face_count)
        record = {"frame_diff": np.nan, "sharpness": np.nan}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        record["brightness"] = float(np.mean(gray))
        small = cv2.resize(gray, (160, 120))

        # ---- temporal: change since the previous frame --------------------
        jumped = False
        if self.previous_gray is not None:
            diff = frame_difference(small, self.previous_gray)
            self.diffs.append(diff)
            record["frame_diff"] = diff
            if diff > config.CUT_DIFF:
                jumped = True
        self.previous_gray = small

        # ---- temporal: did the face "teleport" between two frames? ---------
        if box is not None:
            x, y, w, h = box
            center = (x + w / 2.0, y + h / 2.0)
            if self.previous_center is not None and w > 0:
                moved = np.hypot(center[0] - self.previous_center[0],
                                 center[1] - self.previous_center[1])
                if moved > config.JUMP_FACE_WIDTHS * w:
                    jumped = True
            self.previous_center = center
        else:
            self.previous_center = None
        if jumped:
            self.cut_events += 1

        # ---- frame-level checks on the face region (every Nth frame) -------
        if box is not None and self.frame_number % config.ANALYSIS_EVERY_N_FRAMES == 0:
            x, y, w, h = box
            if w > 20 and h > 20:
                face = cv2.resize(gray[y:y + h, x:x + w], (FACE_PATCH, FACE_PATCH))
                value = sharpness(face)
                self.sharp_values.append(value)
                self.glare_values.append(glare_ratio(face))
                self.moire_values.append(moire_peak(face))
                record["sharpness"] = value
        return record

    def summarise(self):
        """Turn everything collected into the final list of indicators."""
        diffs = np.array(self.diffs) if self.diffs else np.array([np.nan])
        counts = np.array(self.face_counts) if self.face_counts else np.array([0])

        frozen_ratio = float(np.mean(diffs < config.FROZEN_DIFF)) if self.diffs else 0.0
        multi_ratio = float(np.mean(counts > 1))
        lost_ratio = float(np.mean(counts == 0))
        sharp = float(np.median(self.sharp_values)) if self.sharp_values else np.nan
        glare = float(np.median(self.glare_values)) if self.glare_values else np.nan
        moire = float(np.median(self.moire_values)) if self.moire_values else np.nan

        def indicator(name, kind, value, limit, flagged, weight, strong, explanation):
            return {"name": name, "kind": kind, "value": value, "limit": limit,
                    "flagged": bool(flagged), "weight": weight, "strong": strong,
                    "explanation": explanation}

        return [
            indicator("Frozen / repeated frames", "temporal", frozen_ratio,
                      config.FROZEN_RATIO_LIMIT, frozen_ratio > config.FROZEN_RATIO_LIMIT,
                      config.WEIGHT_FROZEN, True,
                      "A real camera always has small noise between frames. Identical "
                      "frames suggest a still image, a frozen or a virtual camera feed."),
            indicator("Second face in view", "temporal", multi_ratio,
                      config.MULTI_FACE_RATIO_LIMIT, multi_ratio > config.MULTI_FACE_RATIO_LIMIT,
                      config.WEIGHT_MULTI_FACE, True,
                      "More than one face was visible (e.g. a photo or phone held next "
                      "to a real person)."),
            indicator("Scene cut / face jump", "temporal", float(self.cut_events),
                      1.0, self.cut_events >= 1,
                      config.WEIGHT_CUT, False,
                      "The picture or face position changed suddenly in a single frame, "
                      "as happens in an edited or spliced clip."),
            indicator("Face lost during session", "temporal", lost_ratio,
                      config.LOST_RATIO_LIMIT, lost_ratio > config.LOST_RATIO_LIMIT,
                      config.WEIGHT_LOST, False,
                      "The face disappeared for a large part of the session."),
            indicator("Blurry face (low sharpness)", "frame", sharp,
                      config.SHARPNESS_MIN, (not np.isnan(sharp)) and sharp < config.SHARPNESS_MIN,
                      config.WEIGHT_BLUR, False,
                      "Re-captured photos and screens are usually less sharp than a "
                      "real face in front of the camera."),
            indicator("Screen pattern (moire)", "frame", moire,
                      config.MOIRE_PEAK_LIMIT, (not np.isnan(moire)) and moire > config.MOIRE_PEAK_LIMIT,
                      config.WEIGHT_MOIRE, False,
                      "A strong repeating pattern was found in the face region, which "
                      "can appear when a screen is filmed."),
            indicator("Glare / reflection", "frame", glare,
                      config.GLARE_RATIO_LIMIT, (not np.isnan(glare)) and glare > config.GLARE_RATIO_LIMIT,
                      config.WEIGHT_GLARE, False,
                      "Large pure-white areas on the face can be reflections from a "
                      "screen or glossy photo."),
        ]
