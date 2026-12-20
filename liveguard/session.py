"""
SESSION - connects Modules 2, 3, 4 and 5 for ONE verification attempt.

The session is a small "state machine". It is always in exactly one phase:

    FIND_FACE -> CALIBRATE -> ( GET_READY -> CHALLENGE ) x N -> DONE

main.py gives it one frame at a time through update(). The session never
touches the camera or the screen, so the same code works with a live webcam,
with a video file, and inside the automatic tests.
"""

import numpy as np

from . import config
from . import liveness
from . import risk
from .video_analysis import VideoAnalyzer


class VerificationSession:
    def __init__(self, tracker, mirrored=True, num_challenges=config.NUM_CHALLENGES):
        self.tracker = tracker
        self.mirrored = mirrored
        self.session_id = liveness.new_session_id()
        self.challenges = liveness.generate_challenges(num_challenges)
        self.analyzer = VideoAnalyzer()

        self.phase = "FIND_FACE"
        self.phase_start = None
        self.index = 0               # which challenge we are on
        self.evaluator = None        # judges the current challenge
        self.baseline = None
        self.results = []            # finished challenge results
        self.error = None            # session-level error (no face, lost ...)
        self.final = None            # the final decision (set when DONE)

        self.stable_frames = 0
        self.lost_since = None       # time at which the face went missing
        self.calib_ear, self.calib_yaw, self.calib_shape, self.calib_mar = [], [], [], []
        self.calib_tries = 0
        self.frame_records = []      # one row of numbers per frame (for the report)
        self.last_face = None        # latest output of the face tracker
        self.last_time = 0.0

        # text for the user interface
        self.instruction = "Look at the camera"
        self.detail = ""
        self.warning = ""
        self.time_fraction = 1.0     # 1 = full time left, 0 = time is up

    # ------------------------------------------------------------------
    def update(self, frame, now):
        """Process one frame. `now` is the time in seconds since the session started."""
        if self.phase == "DONE":
            return
        if self.phase_start is None:
            self.phase_start = now
        self.last_time = now

        # Module 2: where is the face?
        face = self.tracker.process(frame, now)
        self.last_face = face

        # Module 3 (measuring part): eye / mouth / head numbers
        measures = None
        if face["landmarks"] is not None:
            measures = liveness.measure_face(face["landmarks"], self.mirrored)

        # Module 4: passive video checks
        record = self.analyzer.update(frame, face["box"], face["face_count"])

        record.update({
            "time": round(now, 3),
            "phase": self.phase,
            "challenge": self.challenges[self.index]["type"] if self.phase == "CHALLENGE" else "",
            "face_count": face["face_count"],
            "ear": measures["ear"] if measures else np.nan,
            "mar": measures["mar"] if measures else np.nan,
            "yaw": measures["yaw"] if measures else np.nan,
        })
        self.frame_records.append(record)

        # user warnings (shown in the interface)
        if record["brightness"] < config.DARK_BRIGHTNESS:
            self.warning = "Image too dark - add light or uncover the camera"
        elif face["status"] == "NO_FACE":
            self.warning = "No face detected - please face the camera"
        elif face["status"] == "MULTIPLE_FACES":
            self.warning = "More than one face in view"
        else:
            self.warning = ""

        # A face that stays away too long ends the session. Otherwise somebody
        # could pass one challenge and then swap in a photo or another person.
        if face["status"] == "NO_FACE":
            if self.lost_since is None:
                self.lost_since = now          # the moment the face disappeared
        else:
            self.lost_since = None
        if self.phase != "FIND_FACE" and self.lost_since is not None:
            if now - self.lost_since > config.TRACKING_LOST_TIMEOUT:
                self._finish("Face tracking lost for more than %.0f s" % config.TRACKING_LOST_TIMEOUT)
                return

        if self.phase == "FIND_FACE":
            self._find_face(face, now)
        elif self.phase == "CALIBRATE":
            self._calibrate(measures, now)
        elif self.phase == "GET_READY":
            self._get_ready(measures, now)
        elif self.phase == "CHALLENGE":
            self._challenge(measures, now)

    # ------------------------------------------------------------------
    def _fps_estimate(self):
        if len(self.frame_records) < 2 or self.last_time <= 0:
            return 30.0
        return len(self.frame_records) / self.last_time

    def _set_phase(self, phase, now):
        self.phase = phase
        self.phase_start = now

    def _find_face(self, face, now):
        self.instruction = "Position your face in front of the camera"
        self.detail = ""
        self.time_fraction = 1.0 - (now - self.phase_start) / config.FIND_FACE_TIMEOUT
        self.stable_frames = self.stable_frames + 1 if face["status"] == "OK" else 0

        if self.stable_frames >= config.FACE_STABLE_FRAMES:
            self._set_phase("CALIBRATE", now)
        elif now - self.phase_start > config.FIND_FACE_TIMEOUT:
            self._finish("No single face detected within %.0f s" % config.FIND_FACE_TIMEOUT)

    def _calibrate(self, measures, now):
        self.instruction = "Look straight at the camera and keep still"
        self.detail = "Calibrating..." if self.calib_tries == 0 else "Please keep your head still - calibrating again"
        self.time_fraction = 1.0 - (now - self.phase_start) / config.CALIBRATION_SECONDS
        if measures is not None:
            self.calib_ear.append(measures["ear"])
            self.calib_yaw.append(measures["yaw"])
            self.calib_shape.append(measures["shape"])
            self.calib_mar.append(measures["mar"])

        if now - self.phase_start >= config.CALIBRATION_SECONDS:
            # Security check: the baseline is only trusted if the head was
            # still and really facing the camera. Otherwise a replayed video
            # of a moving person could shift the "centre" in its own favour.
            if liveness.calibration_is_stable(self.calib_yaw, self.calib_mar):
                self.baseline = liveness.build_baseline(self.calib_ear, self.calib_yaw, self.calib_shape)
                self._set_phase("GET_READY", now)
                return
            self.calib_tries += 1
            if self.calib_tries >= config.CALIBRATION_MAX_TRIES:
                self._finish("Calibration failed: face was not still and facing the camera")
                return
            self.calib_ear, self.calib_yaw, self.calib_shape, self.calib_mar = [], [], [], []
            self._set_phase("CALIBRATE", now)          # try again

    def _get_ready(self, measures, now):
        """Wait until the user faces the camera again, plus a random delay."""
        challenge = self.challenges[self.index]
        self.instruction = "Face the camera - get ready"
        self.detail = "Challenge %d of %d is coming" % (self.index + 1, len(self.challenges))
        self.time_fraction = 1.0
        waited = now - self.phase_start

        if waited >= challenge["delay"] and liveness.is_centered(measures, self.baseline):
            self.evaluator = liveness.ChallengeEvaluator(challenge, self.baseline, now)
            self._set_phase("CHALLENGE", now)
        elif waited > config.GET_READY_TIMEOUT:
            self.results.append({"type": challenge["type"], "label": challenge["label"],
                                 "passed": False, "time_taken": 0.0,
                                 "reason": "User did not return to a neutral, centred position"})
            self._finish()

    def _challenge(self, measures, now):
        challenge = self.challenges[self.index]
        self.instruction = challenge["label"]
        self.detail = self.evaluator.progress_text()
        self.time_fraction = self.evaluator.time_left(now) / config.CHALLENGE_TIME_LIMIT

        outcome = self.evaluator.update(measures, now)
        if outcome == "IN_PROGRESS":
            return

        self.results.append(self.evaluator.result)
        if outcome == "FAILED":
            self._finish()                 # stop at the first failure (fail closed)
        else:
            self.index += 1
            if self.index >= len(self.challenges):
                self._finish()
            else:
                self._set_phase("GET_READY", now)

    # ------------------------------------------------------------------
    def stop(self, reason):
        """Called from outside when the video/camera stream ends early."""
        if self.phase != "DONE":
            self._finish(reason)

    def _finish(self, error=None):
        """Run Module 5 and store the final decision."""
        self.error = error
        indicators = self.analyzer.summarise()
        self.final = risk.assess(self.results, indicators, len(self.challenges), error)
        self.final["indicators"] = indicators
        self.final["session_id"] = self.session_id
        self.final["duration"] = round(self.last_time, 1)
        self.final["baseline"] = self.baseline
        self.final["fps"] = round(self._fps_estimate(), 1)
        self.phase = "DONE"
        self.instruction = self.final["status"]
        self.detail = ""
        self.warning = ""

    # ------------------------------------------------------------------
    def challenge_summary(self):
        """Short text for the audit log, e.g. 'BLINK:PASS;TURN_LEFT:FAIL'."""
        return ";".join("%s:%s" % (r["type"], "PASS" if r["passed"] else "FAIL")
                        for r in self.results) or "NONE"

    def flag_summary(self):
        if self.final is None:
            return ""
        return ";".join(i["name"] for i in self.final["indicators"] if i["flagged"]) or "NONE"
