"""
LiveGuard - Liveness Detection and Video Manipulation Analysis System
=====================================================================

How to run
    python main.py                    live verification with the webcam
    python main.py --video clip.mp4   feed a recorded video (replay-attack test)
    python main.py --verify-log       check that the audit log was not tampered
    python main.py --stats            statistics + chart over all past sessions

This file only contains the main loop. The real work is in the `liveguard`
package, one file per module of the architecture:

    input_module.py   1. Input Module
    face_tracker.py   2. Face Detection and Tracking
    liveness.py       3. Liveness Verification
    video_analysis.py 4. Video Analysis
    risk.py           5. Risk Assessment
    ui.py, report.py  6. User Interface and Reporting
    session.py        connects the modules for one attempt
    audit_log.py      tamper-evident log + lockout
    config.py         all thresholds
"""

import sys
import time
import argparse

import cv2

from liveguard import config, input_module, ui, report, audit_log
from liveguard.face_tracker import FaceTracker
from liveguard.session import VerificationSession


def finish_session(session, log_dir, report_dir, save_report=True):
    """Things done once when a session ends: audit log, report, console text."""
    final = session.final
    audit_log.append_entry(session.session_id, final["status"], final["risk_score"],
                           session.challenge_summary(), session.flag_summary(),
                           final["duration"], log_dir)
    report_path = None
    if save_report and config.SAVE_SESSION_REPORT:
        report_path = report.save_session_report(session, report_dir)

    print("\n" + "=" * 64)
    print(" %s" % final["status"])
    print(" risk score %d/100 (%s) | session %s | %.1f s | %.0f FPS"
          % (final["risk_score"], final["risk_level"], final["session_id"],
             final["duration"], final["fps"]))
    print("-" * 64)
    for outcome, text in final["reasons"]:
        print(" [%-4s] %s" % (outcome, text))
    if report_path:
        print(" report: %s" % report_path)
    print("=" * 64)
    return report_path


# ---------------------------------------------------------------------------
# Mode 1: live webcam
# ---------------------------------------------------------------------------
def run_live(camera_index, log_dir=config.LOG_DIR, report_dir=config.REPORT_DIR):
    capture, error = input_module.open_camera(camera_index)
    if error:
        # FR-11: camera denied / missing -> clear message, no crash
        print("CAMERA ERROR: " + error)
        words = error.split(". ")
        cv2.imshow(ui.WINDOW_NAME, ui.draw_message(["Camera not available"] + words))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return 1

    tracker = FaceTracker()
    session = None
    final_screen_note = ""
    message = ""
    failed_reads = 0
    fps, last_tick = 0.0, time.time()

    try:
        while True:
            frame = input_module.read_frame(capture)
            if frame is None:
                failed_reads += 1
                if failed_reads > 30:            # camera unplugged / taken away
                    print("CAMERA ERROR: the camera stopped sending frames.")
                    if session is not None and session.phase != "DONE":
                        session.stop("Camera stream stopped")
                        finish_session(session, log_dir, report_dir)
                    break
                continue
            failed_reads = 0

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_tick, 1e-6))   # smoothed FPS
            last_tick = now

            # ---- decide what to draw --------------------------------------
            if session is None:
                screen = ui.draw_idle(frame, audit_log.lockout_remaining(log_dir), message)
            elif session.phase != "DONE":
                session.update(frame, now - session_started)
                if session.phase == "DONE":
                    path = finish_session(session, log_dir, report_dir)
                    final_screen_note = "Report saved: %s" % path if path else ""
                    result_background = frame
                screen = ui.draw_session(frame, session, fps) if session.phase != "DONE" \
                    else ui.draw_result(result_background, session.final, final_screen_note)
            else:
                screen = ui.draw_result(result_background, session.final, final_screen_note)

            cv2.imshow(ui.WINDOW_NAME, screen)
            key = cv2.waitKey(1) & 0xFF

            # ---- keyboard --------------------------------------------------
            if key in (ord("q"), ord("Q"), 27):                      # Q or Esc
                if session is not None and session.phase != "DONE":
                    session.stop("Session cancelled by the user")
                    finish_session(session, log_dir, report_dir)
                break
            if key in (ord("v"), ord("V")) and (session is None or session.phase == "DONE"):
                valid, text = audit_log.verify_log(log_dir)
                print("AUDIT LOG: " + text)
                message, session = text, None
            if key in (ord(" "), ord("r"), ord("R")) and (session is None or session.phase == "DONE"):
                if audit_log.lockout_remaining(log_dir) > 0:
                    session = None                                   # idle screen shows the countdown
                else:
                    tracker.new_session()
                    session = VerificationSession(tracker, mirrored=config.MIRROR_CAMERA)
                    session_started = time.time()
                    message = ""
            # closing the window with the mouse also quits
            if cv2.getWindowProperty(ui.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        # always give the camera back, even if something went wrong
        input_module.release(capture)
        tracker.close()
        cv2.destroyAllWindows()
    return 0


# ---------------------------------------------------------------------------
# Mode 2: recorded video file (used to test replay attacks)
# ---------------------------------------------------------------------------
def run_video(path, display=True, log_dir=config.LOG_DIR, report_dir=config.REPORT_DIR,
              save_report=True, num_challenges=config.NUM_CHALLENGES):
    """Run one session on a video file. Returns the final decision dictionary."""
    capture, error = input_module.open_video(path)
    if error:
        print("VIDEO ERROR: " + error)
        return None

    fps = input_module.get_fps(capture)
    tracker = FaceTracker()
    # a recorded video is not mirrored, and its clock is the frame number
    session = VerificationSession(tracker, mirrored=False, num_challenges=num_challenges)
    frame_number = 0
    last_frame = None
    try:
        while session.phase != "DONE":
            frame = input_module.read_frame(capture, mirror=False)
            if frame is None:
                session.stop("Video ended before the challenges were completed")
                break
            last_frame = frame
            session.update(frame, frame_number / fps)
            frame_number += 1
            if display and session.phase != "DONE":
                cv2.imshow(ui.WINDOW_NAME, ui.draw_session(frame, session, fps))
                if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF in (ord("q"), 27):
                    session.stop("Session cancelled by the user")

        report_path = finish_session(session, log_dir, report_dir, save_report)
        if display and last_frame is not None:
            note = "Report saved: %s" % report_path if report_path else ""
            cv2.imshow(ui.WINDOW_NAME, ui.draw_result(last_frame, session.final, note))
            cv2.waitKey(0)
    finally:
        input_module.release(capture)
        tracker.close()
        if display:
            cv2.destroyAllWindows()
    session.final["frame_records"] = session.frame_records
    return session.final


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="LiveGuard - liveness verification prototype")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="webcam number (default 0)")
    parser.add_argument("--video", help="run on a video file instead of the webcam")
    parser.add_argument("--no-display", action="store_true", help="with --video: do not open a window")
    parser.add_argument("--verify-log", action="store_true", help="check the audit log for tampering")
    parser.add_argument("--stats", action="store_true", help="statistics over all logged sessions")
    args = parser.parse_args()

    if args.verify_log:
        valid, text = audit_log.verify_log()
        print(text)
        return 0 if valid else 2
    if args.stats:
        path, text = report.save_statistics()
        print(text)
        if path:
            print("chart: %s" % path)
        return 0
    if args.video:
        return 0 if run_video(args.video, display=not args.no_display) else 1
    return run_live(args.camera)


if __name__ == "__main__":
    sys.exit(main())
