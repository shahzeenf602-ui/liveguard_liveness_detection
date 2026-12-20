"""
MODULE 6 (part A) - USER INTERFACE

Job:    draw everything the user sees: camera picture, instruction, timer,
        warnings and the final result with reasons.
Input:  the current frame + the session object.
Output: one picture (numpy array) that main.py shows with cv2.imshow().

The interface is drawn with OpenCV only (rectangles, lines and text on top of
the camera frame), so no extra GUI library is needed.
"""

import cv2
import numpy as np

from . import liveness
from . import risk

WINDOW_NAME = "LiveGuard - Liveness Verification"
DISPLAY_WIDTH = 960
FONT = cv2.FONT_HERSHEY_SIMPLEX

# colours are (Blue, Green, Red) because OpenCV uses BGR
WHITE = (255, 255, 255)
GREY = (190, 190, 190)
DARK = (30, 24, 20)
GREEN = (110, 200, 80)
RED = (70, 70, 230)
AMBER = (40, 170, 240)
BLUE = (230, 160, 60)

STATUS_COLOURS = {risk.PASSED: GREEN, risk.FAILED: RED, risk.REVIEW: AMBER}
REASON_COLOURS = {"OK": GREEN, "FAIL": RED, "WARN": AMBER, "INFO": GREY}


def _to_display(frame):
    """Enlarge the camera frame so the text on top of it looks sharp."""
    scale = DISPLAY_WIDTH / float(frame.shape[1])
    display = cv2.resize(frame, (DISPLAY_WIDTH, int(round(frame.shape[0] * scale))))
    return display, scale


def _panel(image, x1, y1, x2, y2, colour=DARK, opacity=0.72):
    """Draw a see-through dark rectangle (so text is readable on any background)."""
    region = image[y1:y2, x1:x2]
    overlay = np.full_like(region, colour)
    image[y1:y2, x1:x2] = cv2.addWeighted(overlay, opacity, region, 1 - opacity, 0)


def _text(image, text, x, y, size=0.7, colour=WHITE, thickness=1):
    cv2.putText(image, text, (int(x), int(y)), FONT, size, colour, thickness, cv2.LINE_AA)


def _text_centered(image, text, y, size=0.9, colour=WHITE, thickness=2):
    (width, _), _ = cv2.getTextSize(text, FONT, size, thickness)
    _text(image, text, (image.shape[1] - width) / 2, y, size, colour, thickness)


def _draw_face(image, face, scale, colour):
    """Corner brackets around the face and small dots on the eye landmarks."""
    if face is None or face["box"] is None:
        return
    x, y, w, h = [int(v * scale) for v in face["box"]]
    arm = max(12, w // 6)
    for cx, cy, dx, dy in [(x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
        cv2.line(image, (cx, cy), (cx + dx * arm, cy), colour, 2, cv2.LINE_AA)
        cv2.line(image, (cx, cy), (cx, cy + dy * arm), colour, 2, cv2.LINE_AA)
    points = face["landmarks"]
    for index in liveness.EYE_A + liveness.EYE_B + [liveness.NOSE_TIP]:
        px, py = points[index] * scale
        cv2.circle(image, (int(px), int(py)), 2, colour, -1, cv2.LINE_AA)


def _footer(image, text):
    height = image.shape[0]
    _panel(image, 0, height - 34, image.shape[1], height)
    _text(image, text, 14, height - 11, 0.5, GREY)


# ---------------------------------------------------------------------------
def draw_idle(frame, lockout_seconds=0, message=""):
    """Start screen."""
    image, _ = _to_display(frame)
    height = image.shape[0]
    _panel(image, 0, 0, image.shape[1], 120)
    _text_centered(image, "LiveGuard", 48, 1.3, WHITE, 2)
    _text_centered(image, "Liveness Detection and Video Manipulation Analysis", 86, 0.65, GREY, 1)

    _panel(image, 0, height - 150, image.shape[1], height - 34)
    if lockout_seconds > 0:
        _text_centered(image, "Too many failed attempts", height - 108, 0.8, RED, 2)
        _text_centered(image, "Locked - try again in %d s" % lockout_seconds, height - 70, 0.75, WHITE, 2)
    else:
        _text_centered(image, "Press SPACE to start verification", height - 100, 0.9, WHITE, 2)
        _text_centered(image, message or "You will be asked to do 3 random actions. Remove masks and face the light.",
                       height - 62, 0.55, GREY, 1)
    _footer(image, "SPACE start   |   V verify audit log   |   Q quit   |   "
                   "Privacy: no video or image is stored")
    return image


def draw_session(frame, session, fps):
    """Screen shown while a verification session is running."""
    image, scale = _to_display(frame)
    width = image.shape[1]

    face_colour = GREEN if session.warning == "" else AMBER
    _draw_face(image, session.last_face, scale, face_colour)

    # top panel: step, instruction, detail
    _panel(image, 0, 0, width, 112)
    if session.phase == "CHALLENGE":
        step = "CHALLENGE %d of %d" % (session.index + 1, len(session.challenges))
        colour = BLUE
    else:
        step = {"FIND_FACE": "STEP 1 - FIND FACE", "CALIBRATE": "STEP 2 - CALIBRATION",
                "GET_READY": "GET READY"}.get(session.phase, session.phase)
        colour = GREY
    _text(image, step, 18, 28, 0.55, colour, 1)
    _text(image, session.instruction, 18, 68, 1.0, WHITE, 2)
    if session.detail:
        _text(image, session.detail, 18, 98, 0.6, GREY, 1)

    # timer bar (shrinks as the time runs out)
    fraction = float(np.clip(session.time_fraction, 0.0, 1.0))
    bar_colour = GREEN if fraction > 0.5 else (AMBER if fraction > 0.25 else RED)
    cv2.rectangle(image, (0, 112), (width, 120), (60, 60, 60), -1)
    cv2.rectangle(image, (0, 112), (int(width * fraction), 120), bar_colour, -1)

    # passed challenges shown as ticks on the right
    done = "  ".join("[%s]" % ("OK" if r["passed"] else "X") for r in session.results)
    if done:
        (text_width, _), _ = cv2.getTextSize(done, FONT, 0.55, 1)
        _text(image, done, width - text_width - 18, 28, 0.55, GREEN, 1)

    if session.warning:
        height = image.shape[0]
        _panel(image, 0, height - 84, width, height - 34, (20, 20, 90), 0.8)
        _text_centered(image, session.warning, height - 51, 0.7, WHITE, 2)

    _footer(image, "Session %s   |   %.0f FPS   |   Q quit" % (session.session_id, fps))
    return image


def draw_result(frame, final, extra_line=""):
    """Final screen: status, risk score and the reason for every check."""
    image, _ = _to_display(frame)
    height, width = image.shape[:2]
    _panel(image, 0, 0, width, height, DARK, 0.86)

    colour = STATUS_COLOURS.get(final["status"], WHITE)
    cv2.rectangle(image, (0, 0), (width, 8), colour, -1)
    _text_centered(image, final["status"], 70, 1.25, colour, 3)
    _text_centered(image, "Risk score %d / 100  (%s)   |   session %s   |   %.1f s"
                   % (final["risk_score"], final["risk_level"], final["session_id"], final["duration"]),
                   108, 0.55, GREY, 1)
    cv2.line(image, (60, 130), (width - 60, 130), (90, 90, 90), 1)

    y = 170
    _text(image, "Checks:", 60, y, 0.6, GREY, 1)
    y += 36
    for outcome, text in final["reasons"][:9]:
        tag_colour = REASON_COLOURS.get(outcome, GREY)
        _text(image, "[%s]" % outcome, 60, y, 0.55, tag_colour, 2)
        _text(image, text[:78], 140, y, 0.55, WHITE, 1)
        y += 32

    _text(image, "This is a prototype assessment, not a guaranteed proof of authenticity.",
          60, height - 86, 0.5, GREY, 1)
    if extra_line:
        _text(image, extra_line[:100], 60, height - 60, 0.5, GREY, 1)
    _footer(image, "R / SPACE try again   |   V verify audit log   |   Q quit")
    return image


def draw_message(lines, colour=RED, size=(540, 960)):
    """A plain message screen (used when the camera cannot be opened)."""
    image = np.full((size[0], size[1], 3), DARK, dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (size[1], 8), colour, -1)
    y = 200
    for number, line in enumerate(lines):
        _text_centered(image, line, y, 0.9 if number == 0 else 0.55,
                       colour if number == 0 else WHITE, 2 if number == 0 else 1)
        y += 50 if number == 0 else 32
    _footer(image, "Press any key to close")
    return image
