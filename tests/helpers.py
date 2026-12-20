"""
Helpers for the automatic tests.

A webcam and a blinking person are not available inside an automatic test, so
we build a "simulated user": a fake face tracker that produces landmark points
with exactly the eye / mouth / head values we want. The rest of the system
(session, liveness, video analysis, risk) is the REAL code.
"""

import numpy as np

from liveguard import liveness

FPS = 30.0


def make_landmarks(ear=0.30, mar=0.02, yaw=0.50, shape=1.10):
    """Build a 478-point landmark array whose measurements equal the arguments."""
    points = np.zeros((478, 2), dtype=float)
    left, right, middle_y = 200.0, 400.0, 240.0
    face_width = right - left

    points[liveness.CHEEK_A] = (left, middle_y)
    points[liveness.CHEEK_B] = (right, middle_y)
    points[liveness.NOSE_TIP] = (left + yaw * face_width, middle_y + 20)
    points[liveness.FOREHEAD] = (300, middle_y - shape * face_width / 2)
    points[liveness.CHIN] = (300, middle_y + shape * face_width / 2)

    for eye, x in ((liveness.EYE_A, 240.0), (liveness.EYE_B, 320.0)):
        eye_width = 40.0
        gap = ear * eye_width
        points[eye[0]] = (x, 200)
        points[eye[3]] = (x + eye_width, 200)
        points[eye[1]] = (x + 13, 200 - gap / 2)
        points[eye[5]] = (x + 13, 200 + gap / 2)
        points[eye[2]] = (x + 27, 200 - gap / 2)
        points[eye[4]] = (x + 27, 200 + gap / 2)

    mouth_width = 60.0
    points[liveness.MOUTH_CORNER_A] = (270, 300)
    points[liveness.MOUTH_CORNER_B] = (270 + mouth_width, 300)
    points[liveness.LIP_TOP] = (300, 300 - mar * mouth_width / 2)
    points[liveness.LIP_BOTTOM] = (300, 300 + mar * mouth_width / 2)
    return points


class SimulatedUser:
    """Fake face tracker. `behaviour` decides how the simulated person acts:

        "cooperative"  does every requested action correctly
        "still"        never does anything (like a photo)
        "opposite"     turns the wrong way when asked to turn
        "always_moving" blinks, opens mouth and shakes head all the time
                       (like a replayed video of somebody moving)
        "leaves"       walks away during the first challenge
        "two_faces"    a second face is visible all the time
    """

    def __init__(self, behaviour="cooperative"):
        self.behaviour = behaviour
        self.session = None        # set after the session is created
        self.lost_frames = 0

    def new_session(self):
        self.lost_frames = 0

    def close(self):
        pass

    def _face(self, ear=0.30, mar=0.02, yaw=0.50, count=1):
        self.lost_frames = 0
        points = make_landmarks(ear, mar, yaw)
        status = "OK" if count == 1 else "MULTIPLE_FACES"
        return {"face_count": count, "landmarks": points, "box": (200, 130, 200, 220),
                "status": status, "lost_frames": 0}

    def _no_face(self):
        self.lost_frames += 1
        return {"face_count": 0, "landmarks": None, "box": None,
                "status": "NO_FACE", "lost_frames": self.lost_frames}

    def process(self, frame, now):
        session = self.session
        count = 2 if self.behaviour == "two_faces" else 1

        if self.behaviour == "always_moving":
            # blink every 0.7 s, slow head shake left-right, mouth opening
            ear = 0.08 if (now % 0.7) < 0.12 else 0.30
            yaw = 0.5 + 0.22 * np.sin(now * 2.0)
            mar = 0.6 if (now % 2.5) > 2.0 else 0.02
            return self._face(ear, mar, yaw)

        if session.phase != "CHALLENGE" or self.behaviour == "still":
            return self._face(count=count)

        kind = session.challenges[session.index]["type"]
        since = now - session.phase_start          # seconds into this challenge

        if self.behaviour == "leaves":
            return self._no_face()
        if since < 0.5:                            # human reaction time
            return self._face(count=count)

        behaviour = self.behaviour
        if kind == "BLINK":
            blinking = ((since - 0.5) % 0.6) < 0.15     # a 150 ms blink every 0.6 s
            return self._face(ear=0.08 if blinking else 0.30, count=count)
        if kind == "TURN_LEFT":
            return self._face(yaw=0.72 if behaviour == "opposite" else 0.28, count=count)
        if kind == "TURN_RIGHT":
            return self._face(yaw=0.28 if behaviour == "opposite" else 0.72, count=count)
        if kind == "OPEN_MOUTH":
            return self._face(mar=0.6, count=count)
        return self._face(count=count)


def noisy_frame(rng):
    """A camera-like frame: flat grey scene + sensor noise (never identical)."""
    return np.clip(120 + rng.normal(0, 6, (480, 640, 3)), 0, 255).astype(np.uint8)


def run_simulated_session(behaviour, seconds=60, num_challenges=3, frozen=False):
    """Run a full REAL session against the simulated user. Returns the session."""
    from liveguard.session import VerificationSession
    rng = np.random.default_rng(3)
    user = SimulatedUser(behaviour)
    session = VerificationSession(user, mirrored=True, num_challenges=num_challenges)
    user.session = session
    pool = [noisy_frame(rng) for _ in range(6)]     # 6 different noisy frames, reused in turn
    frame_number = 0
    while session.phase != "DONE" and frame_number < seconds * FPS:
        frame = pool[0] if frozen else pool[frame_number % len(pool)]
        session.update(frame, frame_number / FPS)
        frame_number += 1
    if session.phase != "DONE":
        session.stop("Test ran out of time")
    return session
