"""
Camera check - a 4 second test of the webcam and of the measuring code.

Use it on a new computer (for example in the lab) BEFORE the real demo:
    python tools/camera_check.py
    python tools/camera_check.py --camera 1

It prints numbers only. No picture is shown or saved.
The numbers tell you whether the thresholds in liveguard/config.py suit this
camera and this lighting.
"""

import os
import sys
import time
import argparse

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from liveguard import config, input_module, liveness, video_analysis   # noqa: E402
from liveguard.face_tracker import FaceTracker                         # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--seconds", type=float, default=4.0)
    args = parser.parse_args()

    capture, error = input_module.open_camera(args.camera)
    if error:
        print("CAMERA ERROR:", error)
        return 1

    tracker = FaceTracker()
    analyzer = video_analysis.VideoAnalyzer()
    ears, yaws, mars, brightness, faces = [], [], [], [], []
    start = time.time()
    frames = 0
    try:
        while time.time() - start < args.seconds:
            frame = input_module.read_frame(capture)
            if frame is None:
                continue
            frames += 1
            now = time.time() - start
            face = tracker.process(frame, now)
            analyzer.update(frame, face["box"], face["face_count"])
            faces.append(face["face_count"])
            brightness.append(float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))))
            if face["landmarks"] is not None:
                m = liveness.measure_face(face["landmarks"])
                ears.append(m["ear"]); yaws.append(m["yaw"]); mars.append(m["mar"])
    finally:
        input_module.release(capture)
        tracker.close()

    elapsed = time.time() - start
    print("Frame size            : %d x %d" % (frame.shape[1], frame.shape[0]))
    print("Processing speed      : %.1f frames per second" % (frames / elapsed))
    print("Average brightness    : %.0f / 255   (below ~60 is too dark)" % np.mean(brightness))
    if analyzer.diffs:
        print("Frame-to-frame change : median %.2f, min %.2f   (frozen limit %.2f)"
              % (np.median(analyzer.diffs), np.min(analyzer.diffs), config.FROZEN_DIFF))
    print("Frames with a face    : %.0f %%" % (100.0 * np.mean(np.array(faces) > 0)))
    if ears:
        print("EAR  (eyes)           : median %.3f  -> blink threshold would be %.3f"
              % (np.median(ears), liveness.build_baseline(ears, yaws)["ear_threshold"]))
        print("Yaw ratio (head)      : median %.3f  (0.5 = facing the camera)" % np.median(yaws))
        print("MAR  (mouth)          : median %.3f  (open limit %.2f)" % (np.median(mars), config.MAR_OPEN_THRESHOLD))
        print("Face sharpness        : median %.0f   (blurry limit %.0f)"
              % (np.median(analyzer.sharp_values), config.SHARPNESS_MIN))
        print("Screen pattern (moire): median %.1f   (limit %.1f)"
              % (np.median(analyzer.moire_values), config.MOIRE_PEAK_LIMIT))
        print("Glare                 : median %.3f  (limit %.2f)"
              % (np.median(analyzer.glare_values), config.GLARE_RATIO_LIMIT))
    else:
        print("No face was seen - sit in front of the camera and run again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
