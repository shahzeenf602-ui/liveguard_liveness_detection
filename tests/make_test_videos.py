"""
Creates small attack-simulation videos in test_data/ for the automatic tests.

The face is the public-domain portrait that ships with matplotlib
(grace_hopper.jpg), so no personal data is needed to test the attack path.

    photo_static.mp4   a still photo shown to the camera         (frozen feed)
    photo_handheld.mp4 the same photo, shaking slightly + noise  (printed-photo attack)
    photo_spliced.mp4  hand-held photo with a sudden jump cut    (edited clip)
    no_face.mp4        an empty scene                            (no face present)

Run:  python tests/make_test_videos.py
"""

import os
import numpy as np
import cv2
import matplotlib.cbook as cbook

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "test_data")
WIDTH, HEIGHT, FPS = 640, 480, 30


def base_scene():
    """A 640x480 picture with the portrait in the middle of a plain wall."""
    photo = cv2.imread(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    photo = cv2.resize(photo, (358, 420))
    scene = np.full((HEIGHT, WIDTH, 3), (150, 160, 165), dtype=np.uint8)
    scene[30:450, 141:499] = photo
    return scene


def write_video(name, frames):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def handheld_frames(scene, seconds, rng):
    """Photo that drifts a few pixels and has camera noise, like a held print."""
    frames = []
    for i in range(int(seconds * FPS)):
        dx = 6 * np.sin(i / 11.0) + rng.normal(0, 0.6)
        dy = 4 * np.cos(i / 17.0) + rng.normal(0, 0.6)
        shift = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(scene, shift, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
        noise = rng.normal(0, 4, frame.shape)
        frames.append(np.clip(frame + noise, 0, 255).astype(np.uint8))
    return frames


def make_all():
    rng = np.random.default_rng(7)
    scene = base_scene()
    paths = {}

    paths["static"] = write_video("photo_static.mp4", [scene] * (FPS * 14))
    paths["handheld"] = write_video("photo_handheld.mp4", handheld_frames(scene, 20, rng))

    # spliced clip: half way through, the picture suddenly changes completely
    part_1 = handheld_frames(scene, 3, rng)
    flipped = cv2.flip(scene, 1)
    flipped = cv2.warpAffine(flipped, np.float32([[1, 0, 130], [0, 1, 0]]), (WIDTH, HEIGHT),
                             borderMode=cv2.BORDER_REPLICATE)
    flipped = cv2.convertScaleAbs(flipped, alpha=0.45, beta=0)      # much darker shot
    part_2 = handheld_frames(flipped, 17, rng)
    paths["spliced"] = write_video("photo_spliced.mp4", part_1 + part_2)

    empty = np.full((HEIGHT, WIDTH, 3), (150, 160, 165), dtype=np.uint8)
    empty_frames = [np.clip(empty + rng.normal(0, 4, empty.shape), 0, 255).astype(np.uint8)
                    for _ in range(FPS * 12)]
    paths["no_face"] = write_video("no_face.mp4", empty_frames)
    return paths


if __name__ == "__main__":
    for name, path in make_all().items():
        print("%-9s %s" % (name, path))
