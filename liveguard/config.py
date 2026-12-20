"""
config.py - every tunable number of the project lives in this one file.

If a threshold needs to change (different webcam, different lighting, stricter
security) it is changed HERE and nowhere else. Each value has a short note
saying what it means and why that value was chosen.
"""

import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_landmarker.task")
LOG_DIR = os.path.join(BASE_DIR, "logs")          # audit log + secret key
REPORT_DIR = os.path.join(BASE_DIR, "reports")    # per-session charts / CSV

# --------------------------------------------------------------------------
# 1. Input module
# --------------------------------------------------------------------------
CAMERA_INDEX = 0        # 0 = default webcam
FRAME_WIDTH = 640       # every frame is resized to this width (pre-processing)
MIRROR_CAMERA = True    # flip the webcam image so it behaves like a mirror

# --------------------------------------------------------------------------
# 2. Face detection and tracking
# --------------------------------------------------------------------------
MAX_FACES = 2                 # we look for 2 so that we can notice a 2nd face
FIND_FACE_TIMEOUT = 10.0      # seconds to wait for a face before giving up
FACE_STABLE_FRAMES = 10       # face must be seen this many frames in a row
TRACKING_LOST_TIMEOUT = 2.0   # face missing this long => session fails

# --------------------------------------------------------------------------
# 3. Liveness verification (challenge - response)
# --------------------------------------------------------------------------
NUM_CHALLENGES = 3            # challenges asked per session (max 4)
CHALLENGE_TIME_LIMIT = 7.0    # seconds allowed for each challenge
CALIBRATION_SECONDS = 2.0     # time used to learn the user's "normal" face
CALIBRATION_MAX_TRIES = 3     # calibration is repeated if the user was not still
CALIB_MAX_YAW_SPREAD = 0.06   # head may move at most this much while calibrating
CALIB_MAX_OFF_CENTER = 0.12   # and must really face the camera (yaw near 0.5)
GET_READY_TIMEOUT = 6.0       # max wait for the user to face the camera again
RANDOM_DELAY_RANGE = (0.6, 1.8)   # random pause before each challenge (sec)

# Blink (Eye Aspect Ratio = EAR)
EAR_CLOSED_FACTOR = 0.72      # eye is "closed" if EAR < baseline * this
EAR_THRESHOLD_MIN = 0.12      # safety limits for the computed threshold
EAR_THRESHOLD_MAX = 0.26
BLINK_MIN_FRAMES = 1          # closed frames needed (a fast blink at 15 FPS is 1 frame)
BLINK_FACE_SHAPE_MIN = 0.88   # face height/width must stay >= 88 % of normal in a blink
BLINK_MAX_SECONDS = 0.8       # longer than this is "eyes shut", not a blink
BLINK_COUNT_CHOICES = (2, 3)  # the session randomly asks for 2 or 3 blinks

# Head turn (yaw ratio = where the nose sits between the two cheeks, 0..1)
TURN_THRESHOLD = 0.13         # nose must move this far from the centre value
CENTER_TOLERANCE = 0.06       # |offset| below this counts as "facing camera"
HOLD_FRAMES = 3               # pose must be held this many frames to count

# Mouth open (Mouth Aspect Ratio = MAR)
MAR_OPEN_THRESHOLD = 0.35     # lip gap / mouth width above this = open

# --------------------------------------------------------------------------
# 4. Video analysis (passive checks). weight = points added to the risk score
# --------------------------------------------------------------------------
ANALYSIS_EVERY_N_FRAMES = 3   # heavy face-region checks run on every 3rd frame

FROZEN_DIFF = 0.15            # mean pixel change below this = identical frame
FROZEN_RATIO_LIMIT = 0.30     # >30 % identical frames => frozen / looped feed
CUT_DIFF = 45.0               # mean pixel change above this = scene cut
JUMP_FACE_WIDTHS = 0.60       # face "teleports" > 0.6 face-widths in 1 frame
MULTI_FACE_RATIO_LIMIT = 0.10 # second face visible in >10 % of frames
LOST_RATIO_LIMIT = 0.20       # face missing in >20 % of frames
SHARPNESS_MIN = 20.0          # Laplacian variance below this = blurry face
GLARE_RATIO_LIMIT = 0.08      # >8 % of face pixels are pure white
MOIRE_PEAK_LIMIT = 7.0        # repeating-pattern strength (natural faces are ~4)
DARK_BRIGHTNESS = 40.0        # average brightness below this = too dark to verify

WEIGHT_FROZEN = 50
WEIGHT_MULTI_FACE = 40
WEIGHT_CUT = 30
WEIGHT_LOST = 20
WEIGHT_BLUR = 15
WEIGHT_MOIRE = 15
WEIGHT_GLARE = 10

# --------------------------------------------------------------------------
# 5. Risk assessment (transparent rules, NOT a probability)
# --------------------------------------------------------------------------
WEIGHT_CHALLENGE_FAILED = 60
RISK_REVIEW_SCORE = 25        # score >= 25  -> Manual Review Required
RISK_FAIL_SCORE = 60          # score >= 60  -> Verification Failed

# --------------------------------------------------------------------------
# 6. Security controls around the session
# --------------------------------------------------------------------------
LOCKOUT_ENABLED = True
MAX_FAILED_ATTEMPTS = 3       # consecutive failures before lockout
LOCKOUT_WINDOW_SECONDS = 300  # failures are counted inside this window
LOCKOUT_SECONDS = 60          # how long the user must wait

SAVE_SESSION_REPORT = True    # save numbers + chart (never images / video)
