"""
MODULE 2 - FACE DETECTION AND TRACKING

Job:    find the face in every frame, give its landmark points, and keep track
        of whether the face is still there.
Input:  one BGR frame + its timestamp.
Output: a dictionary:
            face_count  - how many faces were found (0, 1 or 2)
            landmarks   - numpy array (478, 2) of pixel points for the main face
            box         - (x, y, w, h) rectangle around the face
            status      - "OK", "NO_FACE" or "MULTIPLE_FACES"
            lost_frames - how many frames in a row had no face

The landmark model is MediaPipe Face Landmarker (a small pre-trained network
from Google). It is the ONLY pre-trained model in the project. Everything that
happens after it (blink, head turn, risk ...) is our own numpy maths.
"""

import os
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

from . import config


class FaceTracker:
    def __init__(self, model_path=config.MODEL_PATH, max_faces=config.MAX_FACES):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                "Face landmark model not found at %s (see README, 'Setup')." % model_path)

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            # VIDEO mode = the model also uses the previous frame, so the face
            # is *tracked* between frames instead of searched from zero.
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.lost_frames = 0        # consecutive frames without a face
        self.last_timestamp = -1    # MediaPipe needs strictly increasing time
        self.time_offset = 0

    def new_session(self):
        """Each session counts its time from 0 again, but MediaPipe needs
        timestamps that only go up, so we continue from the last one used."""
        self.time_offset = self.last_timestamp + 1
        self.lost_frames = 0

    def process(self, frame, time_seconds):
        """Detect/track the face in one frame and return the result dictionary."""
        height, width = frame.shape[:2]

        # MediaPipe expects RGB, OpenCV gives BGR.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        timestamp = self.time_offset + int(time_seconds * 1000)
        if timestamp <= self.last_timestamp:
            timestamp = self.last_timestamp + 1
        self.last_timestamp = timestamp

        result = self.landmarker.detect_for_video(image, timestamp)
        faces = result.face_landmarks
        face_count = len(faces)

        if face_count == 0:
            self.lost_frames += 1
            return {"face_count": 0, "landmarks": None, "box": None,
                    "status": "NO_FACE", "lost_frames": self.lost_frames}

        self.lost_frames = 0

        # Landmarks come as fractions (0..1) of the image; convert to pixels.
        all_points = []
        for face in faces:
            points = np.array([[lm.x * width, lm.y * height] for lm in face])
            all_points.append(points)

        # If there are two faces, the "main" face is the biggest one.
        def face_area(points):
            return np.ptp(points[:, 0]) * np.ptp(points[:, 1])
        main = max(all_points, key=face_area)

        x1, y1 = main.min(axis=0)
        x2, y2 = main.max(axis=0)
        box = (int(max(x1, 0)), int(max(y1, 0)),
               int(min(x2, width - 1) - max(x1, 0)), int(min(y2, height - 1) - max(y1, 0)))

        status = "OK" if face_count == 1 else "MULTIPLE_FACES"
        return {"face_count": face_count, "landmarks": main, "box": box,
                "status": status, "lost_frames": 0}

    def close(self):
        self.landmarker.close()
