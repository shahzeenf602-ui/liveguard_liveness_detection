"""
MODULE 1 - INPUT MODULE

Job:    open the webcam (or a video file), read frames, pre-process them.
Input:  camera index or video file path.
Output: pre-processed BGR frames (numpy arrays) and clear error messages.

Only OpenCV is used here.
"""

import os
import cv2

from . import config


def open_camera(index=config.CAMERA_INDEX):
    """Try to open the webcam.

    Returns (capture, error_message). Exactly one of them is None.
    This is where "camera permission denied / camera busy" is handled (FR-11):
    we never let the program crash, we return a readable message instead.
    """
    # CAP_DSHOW is the DirectShow backend - it opens webcams fastest on Windows.
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(index)          # fall back to the default backend

    if not capture.isOpened():
        capture.release()
        return None, ("Could not open camera %d. Check that a webcam is connected, "
                      "that no other app is using it, and that camera permission "
                      "is allowed in Windows Settings > Privacy > Camera." % index)

    # A camera can "open" but still give no pictures (permission blocked),
    # so we test by actually reading a few frames.
    for _ in range(10):
        ok, frame = capture.read()
        if ok and frame is not None:
            return capture, None

    capture.release()
    return None, ("Camera %d opened but returned no frames. Camera access is "
                  "probably blocked by the privacy settings." % index)


def open_video(path):
    """Open a video file (used to test replay attacks and for automatic tests)."""
    if not os.path.isfile(path):
        return None, "Video file not found: %s" % path
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        capture.release()
        return None, "Could not read video file: %s" % path
    return capture, None


def get_fps(capture, default=30.0):
    """Frames per second reported by the source (falls back to 30)."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1 or fps > 240:
        return default
    return float(fps)


def preprocess(frame, mirror):
    """Basic pre-processing: resize to a fixed width and (optionally) mirror.

    A fixed width means every later module works with the same frame size, so
    thresholds measured in pixels behave the same on every webcam.
    """
    height, width = frame.shape[:2]
    if width != config.FRAME_WIDTH:
        scale = config.FRAME_WIDTH / float(width)
        frame = cv2.resize(frame, (config.FRAME_WIDTH, int(round(height * scale))))
    if mirror:
        frame = cv2.flip(frame, 1)                 # 1 = flip left <-> right
    return frame


def read_frame(capture, mirror=config.MIRROR_CAMERA):
    """Read one frame. Returns the pre-processed frame, or None if reading failed."""
    ok, frame = capture.read()
    if not ok or frame is None:
        return None
    return preprocess(frame, mirror)


def release(capture):
    """Always release the camera so other programs can use it again."""
    if capture is not None:
        capture.release()
