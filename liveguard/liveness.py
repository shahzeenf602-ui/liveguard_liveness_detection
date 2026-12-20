"""
MODULE 3 - LIVENESS VERIFICATION (challenge - response)

Job:    1. measure the face (eye opening, mouth opening, head direction),
        2. create a RANDOM list of challenges,
        3. decide whether each challenge was done correctly and in time.
Input:  face landmarks from Module 2, the time, and the user's baseline.
Output: one result dictionary per challenge
            {type, label, passed, reason, time_taken}

Security idea: this is a challenge-response protocol. The system asks for
something the attacker cannot know in advance (a random action, after a random
delay), so a photo or a pre-recorded video cannot give the right answer.

Only numpy is used for the maths.
"""

import secrets
import numpy as np

from . import config

# ---------------------------------------------------------------------------
# Landmark numbers (fixed positions in MediaPipe's 478-point face mesh)
# ---------------------------------------------------------------------------
# Six points around each eye: [corner, top1, top2, corner, bottom2, bottom1]
EYE_A = [33, 160, 158, 133, 153, 144]
EYE_B = [362, 385, 387, 263, 373, 380]
NOSE_TIP = 1
CHEEK_A = 234          # edge of the face on one side
CHEEK_B = 454          # edge of the face on the other side
LIP_TOP, LIP_BOTTOM = 13, 14
FOREHEAD, CHIN = 10, 152
MOUTH_CORNER_A, MOUTH_CORNER_B = 78, 308


def distance(points, a, b):
    """Straight-line (Euclidean) distance between two landmark points."""
    return float(np.linalg.norm(points[a] - points[b]))


def eye_aspect_ratio(points, eye):
    """EAR = (two vertical eye distances) / (2 * horizontal eye distance).

    Open eye  -> about 0.25 to 0.35
    Closed eye-> about 0.05 to 0.15
    It is a RATIO, so it does not change when the user sits nearer or further.
    """
    vertical_1 = distance(points, eye[1], eye[5])
    vertical_2 = distance(points, eye[2], eye[4])
    horizontal = distance(points, eye[0], eye[3])
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def mouth_aspect_ratio(points):
    """MAR = gap between the lips / width of the mouth. Closed ~0, open > 0.35."""
    width = distance(points, MOUTH_CORNER_A, MOUTH_CORNER_B)
    if width == 0:
        return 0.0
    return distance(points, LIP_TOP, LIP_BOTTOM) / width


def yaw_ratio(points):
    """Where is the nose between the two cheek edges? 0 = far left of the
    picture, 0.5 = exactly in the middle (facing the camera), 1 = far right.

    When the head turns, the nose (which sticks out) moves towards one cheek
    edge, so this ratio moves away from 0.5.
    """
    left_x = min(points[CHEEK_A][0], points[CHEEK_B][0])
    right_x = max(points[CHEEK_A][0], points[CHEEK_B][0])
    if right_x - left_x == 0:
        return 0.5
    return float((points[NOSE_TIP][0] - left_x) / (right_x - left_x))


def measure_face(points, mirrored=True):
    """Turn 478 landmark points into the few numbers the challenges need."""
    ear = (eye_aspect_ratio(points, EYE_A) + eye_aspect_ratio(points, EYE_B)) / 2.0
    yaw = yaw_ratio(points)
    if not mirrored:
        # In a non-mirrored picture the person's left is on the picture's
        # right, so we flip the ratio to keep "smaller = user's left".
        yaw = 1.0 - yaw
    # face height / face width: gets smaller when a flat photo is tilted back
    width = distance(points, CHEEK_A, CHEEK_B)
    shape = distance(points, FOREHEAD, CHIN) / width if width else 0.0
    return {"ear": ear, "mar": mouth_aspect_ratio(points), "yaw": yaw, "shape": shape}


# ---------------------------------------------------------------------------
# Baseline (calibration)
# ---------------------------------------------------------------------------
def build_baseline(ear_values, yaw_values, shape_values=()):
    """Learn what THIS user looks like when relaxed and facing the camera.

    People have different eye shapes and wear glasses, so one fixed blink
    threshold does not suit everyone. We take the median of ~2 seconds of
    frames (median ignores a blink that happens during calibration).
    """
    ear = float(np.median(ear_values)) if len(ear_values) else 0.28
    yaw = float(np.median(yaw_values)) if len(yaw_values) else 0.5
    threshold = ear * config.EAR_CLOSED_FACTOR
    threshold = float(np.clip(threshold, config.EAR_THRESHOLD_MIN, config.EAR_THRESHOLD_MAX))
    shape = float(np.median(shape_values)) if len(shape_values) else 0.0
    return {"ear": ear, "yaw": yaw, "ear_threshold": threshold, "shape": shape}


def calibration_is_stable(yaw_values, mar_values):
    """Was the user still, facing the camera, with the mouth closed?

    The middle 90 % of the yaw values must lie close together (percentiles
    ignore one or two noisy frames) and their median must be near 0.5.
    """
    if len(yaw_values) < 10:
        return False
    spread = float(np.percentile(yaw_values, 95) - np.percentile(yaw_values, 5))
    off_center = abs(float(np.median(yaw_values)) - 0.5)
    mouth_closed = float(np.median(mar_values)) < config.MAR_OPEN_THRESHOLD * 0.6
    return (spread <= config.CALIB_MAX_YAW_SPREAD
            and off_center <= config.CALIB_MAX_OFF_CENTER
            and mouth_closed)


# ---------------------------------------------------------------------------
# Random challenge generation
# ---------------------------------------------------------------------------
CHALLENGE_TYPES = ["BLINK", "TURN_LEFT", "TURN_RIGHT", "OPEN_MOUTH"]

INSTRUCTIONS = {
    "BLINK": "Blink your eyes %d times",
    "TURN_LEFT": "Turn your head to YOUR LEFT",
    "TURN_RIGHT": "Turn your head to YOUR RIGHT",
    "OPEN_MOUTH": "Open your mouth wide",
}


def generate_challenges(count=config.NUM_CHALLENGES):
    """Pick `count` different challenges in a random order.

    We use the `secrets` module (the operating system's cryptographically
    secure random generator), NOT the normal `random` module. `random` is
    predictable if an attacker learns its seed; `secrets` is designed for
    security decisions such as tokens and challenges.
    """
    count = max(1, min(count, len(CHALLENGE_TYPES)))
    secure_random = secrets.SystemRandom()
    chosen = secure_random.sample(CHALLENGE_TYPES, count)   # no repeats, random order

    challenges = []
    for kind in chosen:
        challenge = {"type": kind, "target": 1,
                     # random pause before the instruction appears, so a
                     # recorded video cannot be timed in advance
                     "delay": secure_random.uniform(*config.RANDOM_DELAY_RANGE)}
        if kind == "BLINK":
            challenge["target"] = secure_random.choice(config.BLINK_COUNT_CHOICES)
            challenge["label"] = INSTRUCTIONS[kind] % challenge["target"]
        else:
            challenge["label"] = INSTRUCTIONS[kind]
        challenges.append(challenge)
    return challenges


def new_session_id():
    """A random one-time identifier (nonce) for the session."""
    return secrets.token_hex(8)


# ---------------------------------------------------------------------------
# Challenge evaluation
# ---------------------------------------------------------------------------
class ChallengeEvaluator:
    """Watches the face measurements frame by frame for ONE challenge.

    Call update() once per frame. It returns "IN_PROGRESS", "PASSED" or
    "FAILED". After that, read .result for the details.
    """

    def __init__(self, challenge, baseline, start_time):
        self.challenge = challenge
        self.baseline = baseline
        self.start_time = start_time
        self.result = None

        self.blink_count = 0
        self.eyes_seen_open = False  # a blink must START from open eyes
        self.closed_frames = 0       # frames in a row with eyes closed
        self.closed_since = None     # time the current eye-closure started
        self.closure_tilted = False  # the whole face got shorter during the closure
        self.hold_frames = 0         # frames in a row the correct pose was held
        self.wrong_frames = 0        # frames in a row a WRONG pose was held

    # -- helpers -----------------------------------------------------------
    def time_left(self, now):
        return max(0.0, config.CHALLENGE_TIME_LIMIT - (now - self.start_time))

    def progress_text(self):
        if self.challenge["type"] == "BLINK":
            return "Blinks: %d / %d" % (self.blink_count, self.challenge["target"])
        return ""

    def _finish(self, passed, reason, now):
        self.result = {
            "type": self.challenge["type"],
            "label": self.challenge["label"],
            "passed": passed,
            "reason": reason,
            "time_taken": round(now - self.start_time, 2),
        }
        return "PASSED" if passed else "FAILED"

    # -- main --------------------------------------------------------------
    def update(self, measures, now):
        """measures = {"ear", "mar", "yaw", "shape"} for this frame, or None if no face."""
        if self.result is not None:
            return "PASSED" if self.result["passed"] else "FAILED"

        # Rule 1: every challenge has a time limit.
        if now - self.start_time > config.CHALLENGE_TIME_LIMIT:
            return self._finish(False, "Time limit exceeded (%.0f s)"
                                % config.CHALLENGE_TIME_LIMIT, now)

        if measures is None:          # no face in this frame: nothing to judge
            self.closed_frames = 0
            self.hold_frames = 0
            return "IN_PROGRESS"

        kind = self.challenge["type"]
        # offset < 0 : user turned to their left, offset > 0 : to their right
        offset = measures["yaw"] - self.baseline["yaw"]
        turned_left = offset < -config.TURN_THRESHOLD
        turned_right = offset > config.TURN_THRESHOLD

        # ------------------------------------------------------------ BLINK
        if kind == "BLINK":
            # A head turn was NOT requested. A replayed video full of random
            # movement would show one, so it fails the challenge.
            self.wrong_frames = self.wrong_frames + 1 if (turned_left or turned_right) else 0
            if self.wrong_frames >= config.HOLD_FRAMES:
                return self._finish(False, "Unexpected head turn during blink challenge", now)

            if measures["ear"] >= self.baseline["ear_threshold"]:
                self.eyes_seen_open = True
            elif not self.eyes_seen_open:
                # eyes were already closed when the challenge began: that
                # closure started before the request, so it does not count
                return "IN_PROGRESS"

            if measures["ear"] < self.baseline["ear_threshold"]:
                if self.closed_frames == 0:
                    self.closed_since = now
                    self.closure_tilted = False
                self.closed_frames += 1
                # Anti-spoof guard: in a real blink ONLY the eyes change. If
                # the whole face becomes shorter at the same moment, somebody
                # is tilting a flat photo backwards to imitate a blink.
                shape_limit = self.baseline.get("shape", 0.0) * config.BLINK_FACE_SHAPE_MIN
                if measures.get("shape", 1.0) < shape_limit:
                    self.closure_tilted = True
            else:
                # Eyes just re-opened: was that closure a real blink?
                if self.closed_frames >= config.BLINK_MIN_FRAMES and not self.closure_tilted:
                    if now - self.closed_since <= config.BLINK_MAX_SECONDS:
                        self.blink_count += 1
                self.closed_frames = 0

            if self.blink_count >= self.challenge["target"]:
                return self._finish(True, "%d blinks detected" % self.blink_count, now)
            return "IN_PROGRESS"

        # ------------------------------------------------- TURN LEFT / RIGHT
        if kind in ("TURN_LEFT", "TURN_RIGHT"):
            correct = turned_left if kind == "TURN_LEFT" else turned_right
            wrong = turned_right if kind == "TURN_LEFT" else turned_left

            self.hold_frames = self.hold_frames + 1 if correct else 0
            self.wrong_frames = self.wrong_frames + 1 if wrong else 0

            if self.hold_frames >= config.HOLD_FRAMES:
                return self._finish(True, "Head turn detected in the requested direction", now)
            if self.wrong_frames >= config.HOLD_FRAMES:
                return self._finish(False, "Head turned in the WRONG direction", now)
            return "IN_PROGRESS"

        # -------------------------------------------------------- OPEN MOUTH
        if kind == "OPEN_MOUTH":
            self.wrong_frames = self.wrong_frames + 1 if (turned_left or turned_right) else 0
            if self.wrong_frames >= config.HOLD_FRAMES:
                return self._finish(False, "Unexpected head turn during mouth challenge", now)

            self.hold_frames = self.hold_frames + 1 if measures["mar"] > config.MAR_OPEN_THRESHOLD else 0
            if self.hold_frames >= config.HOLD_FRAMES:
                return self._finish(True, "Open mouth detected", now)
            return "IN_PROGRESS"

        return self._finish(False, "Unknown challenge type", now)


def is_centered(measures, baseline):
    """True when the user is facing the camera with a neutral face."""
    if measures is None:
        return False
    offset = measures["yaw"] - baseline["yaw"]
    return (abs(offset) < config.CENTER_TOLERANCE
            and measures["mar"] < config.MAR_OPEN_THRESHOLD * 0.6)
