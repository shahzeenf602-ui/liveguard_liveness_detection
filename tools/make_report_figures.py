"""
Produces the screenshots and charts used in the project report, without
needing a person in front of the camera:

    docs/screenshots/ui_*.png      real screens drawn by liveguard/ui.py
    docs/screenshots/chart_*.png   real session charts drawn by report.py
    docs/screenshots/statistics.png

Attack screens use the public-domain test portrait (photo-attack videos).
The "genuine user" chart comes from the simulated user of the test suite.

Run:  python tools/make_report_figures.py
"""

import os
import sys
import shutil
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from liveguard import input_module, ui, report, audit_log   # noqa: E402
from liveguard.face_tracker import FaceTracker              # noqa: E402
from liveguard.session import VerificationSession           # noqa: E402
import helpers                                              # noqa: E402
import make_test_videos                                     # noqa: E402

OUT = os.path.join(ROOT, "docs", "screenshots")


def log_session(session, log_dir):
    final = session.final
    audit_log.append_entry(session.session_id, final["status"], final["risk_score"],
                           session.challenge_summary(), session.flag_summary(), final["duration"], log_dir)


def main():
    os.makedirs(OUT, exist_ok=True)
    work = tempfile.mkdtemp()
    log_dir = os.path.join(work, "logs")
    videos = make_test_videos.make_all()

    # ---- 1. photo attack: screens while running and at the end -------------
    capture, _ = input_module.open_video(videos["handheld"])
    tracker = FaceTracker()
    session = VerificationSession(tracker, mirrored=False)
    number, saved = 0, set()
    while session.phase != "DONE":
        frame = input_module.read_frame(capture, mirror=False)
        if frame is None:
            session.stop("Video ended")
            break
        session.update(frame, number / 30.0)
        number += 1
        for phase, name in (("CALIBRATE", "ui_1_calibration.png"), ("CHALLENGE", "ui_2_challenge.png")):
            if session.phase == phase and phase not in saved and number % 30 == 20:
                cv2.imwrite(os.path.join(OUT, name), ui.draw_session(frame, session, 30.0))
                saved.add(phase)
    cv2.imwrite(os.path.join(OUT, "ui_3_result_failed.png"),
                ui.draw_result(frame if frame is not None else last, session.final, "Report saved: reports/session_%s.png" % session.session_id))
    shutil.copy(report.save_session_report(session, work), os.path.join(OUT, "chart_photo_attack.png"))
    log_session(session, log_dir)
    input_module.release(capture)
    tracker.close()

    # idle screen
    idle_frame = input_module.preprocess(make_test_videos.base_scene(), mirror=False)
    cv2.imwrite(os.path.join(OUT, "ui_0_start.png"), ui.draw_idle(idle_frame))

    # ---- 2. simulated genuine user: passed screen + chart ------------------
    session = helpers.run_simulated_session("cooperative")
    plain = np.full((480, 640, 3), (70, 62, 56), dtype=np.uint8)
    cv2.imwrite(os.path.join(OUT, "ui_4_result_passed.png"),
                ui.draw_result(plain, session.final, "Report saved: reports/session_%s.png" % session.session_id))
    shutil.copy(report.save_session_report(session, work), os.path.join(OUT, "chart_genuine_user.png"))
    log_session(session, log_dir)

    # ---- 3. a few more sessions so that the statistics chart has content ---
    for behaviour in ("cooperative", "cooperative", "still", "opposite", "two_faces", "always_moving", "cooperative"):
        log_session(helpers.run_simulated_session(behaviour), log_dir)
    path, text = report.save_statistics(log_dir, work)
    shutil.copy(path, os.path.join(OUT, "statistics.png"))
    print(text)
    print(audit_log.verify_log(log_dir)[1])
    shutil.rmtree(work, ignore_errors=True)
    print("figures saved in", OUT)


if __name__ == "__main__":
    main()
