"""
Automatic tests for LiveGuard.      Run:   python -m pytest -v

The test names follow the test IDs of the project proposal (T-01 ... T-10),
followed by extra security tests (S-..) and unit tests (U-..).
"""

import os
import sys
import shutil

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from liveguard import config, liveness, risk, audit_log, input_module, video_analysis, report  # noqa: E402
from liveguard.face_tracker import FaceTracker                                               # noqa: E402
import helpers                                                                               # noqa: E402
import make_test_videos                                                                      # noqa: E402
import main as app                                                                           # noqa: E402

BASELINE = {"ear": 0.30, "yaw": 0.50, "ear_threshold": 0.216, "shape": 1.10}


@pytest.fixture(scope="session")
def videos():
    return make_test_videos.make_all()


@pytest.fixture()
def log_dir(tmp_path):
    return str(tmp_path / "logs")


def flagged(final, name):
    return [i for i in final["indicators"] if i["name"].startswith(name)][0]["flagged"]


# =========================================================================
# Proposal test scenarios
# =========================================================================
def test_T01_video_source_opens_and_gives_frames(videos):
    capture, error = input_module.open_video(videos["handheld"])
    assert error is None
    frame = input_module.read_frame(capture, mirror=False)
    input_module.release(capture)
    assert frame is not None and frame.shape[1] == config.FRAME_WIDTH


def test_T02_camera_not_available_gives_message_not_crash():
    capture, error = input_module.open_camera(57)          # camera 57 does not exist
    assert capture is None
    assert "camera" in error.lower()
    capture, error = input_module.open_video("does_not_exist.mp4")
    assert capture is None and "not found" in error


def test_T03_face_detected_and_tracked(videos):
    capture, _ = input_module.open_video(videos["handheld"])
    tracker = FaceTracker()
    statuses = []
    for number in range(30):
        frame = input_module.read_frame(capture, mirror=False)
        face = tracker.process(frame, number / 30.0)
        statuses.append(face["status"])
    input_module.release(capture)
    tracker.close()
    assert statuses.count("OK") == 30                      # tracked in every frame
    assert face["landmarks"].shape == (478, 2)
    assert face["box"][2] > 50


def test_T04_no_face_is_reported_and_not_passed(videos, log_dir):
    final = app.run_video(videos["no_face"], display=False, log_dir=log_dir, save_report=False)
    assert final["status"] == risk.FAILED
    assert any("No single face" in text for _, text in final["reasons"])


def test_T05_correct_blink_challenge_passes():
    challenge = {"type": "BLINK", "target": 2, "label": "Blink your eyes 2 times"}
    evaluator = liveness.ChallengeEvaluator(challenge, BASELINE, start_time=0.0)
    outcome = "IN_PROGRESS"
    for number in range(90):                               # 3 seconds at 30 FPS
        now = number / 30.0
        blinking = (0.5 <= now < 0.65) or (1.2 <= now < 1.35)
        measures = {"ear": 0.08 if blinking else 0.30, "mar": 0.02, "yaw": 0.50, "shape": 1.10}
        outcome = evaluator.update(measures, now)
        if outcome != "IN_PROGRESS":
            break
    assert outcome == "PASSED"
    assert evaluator.result["time_taken"] < 2.0


def test_T06_incomplete_challenge_times_out():
    challenge = {"type": "BLINK", "target": 3, "label": "Blink your eyes 3 times"}
    evaluator = liveness.ChallengeEvaluator(challenge, BASELINE, start_time=0.0)
    outcome = "IN_PROGRESS"
    for number in range(300):
        now = number / 30.0
        blinking = 0.5 <= now < 0.65                       # only ONE blink
        measures = {"ear": 0.08 if blinking else 0.30, "mar": 0.02, "yaw": 0.50, "shape": 1.10}
        outcome = evaluator.update(measures, now)
        if outcome != "IN_PROGRESS":
            break
    assert outcome == "FAILED"
    assert "Time limit" in evaluator.result["reason"]


@pytest.mark.parametrize("kind,yaw", [("TURN_LEFT", 0.28), ("TURN_RIGHT", 0.72)])
def test_T07_head_turn_is_evaluated(kind, yaw):
    challenge = {"type": kind, "target": 1, "label": kind}
    evaluator = liveness.ChallengeEvaluator(challenge, BASELINE, 0.0)
    outcome = "IN_PROGRESS"
    for number in range(60):
        measures = {"ear": 0.30, "mar": 0.02, "yaw": yaw if number > 10 else 0.50, "shape": 1.10}
        outcome = evaluator.update(measures, number / 30.0)
        if outcome != "IN_PROGRESS":
            break
    assert outcome == "PASSED"


def test_T08_tracking_lost_ends_session_safely():
    session = helpers.run_simulated_session("leaves")
    assert session.final["status"] == risk.FAILED
    assert "tracking lost" in (session.error or "").lower()


def test_T09_video_analysis_output_format():
    session = helpers.run_simulated_session("cooperative")
    indicators = session.final["indicators"]
    assert len(indicators) == 7
    for indicator in indicators:
        assert set(indicator) == {"name", "kind", "value", "limit", "flagged",
                                  "weight", "strong", "explanation"}
        assert indicator["kind"] in ("temporal", "frame")


def test_T10_combined_decision_genuine_user_passes():
    session = helpers.run_simulated_session("cooperative")
    final = session.final
    assert final["status"] == risk.PASSED
    assert final["risk_level"] == "LOW"
    assert len(session.results) == 3 and all(r["passed"] for r in session.results)


# =========================================================================
# Security tests (attack simulations)
# =========================================================================
def test_S01_static_photo_attack_is_rejected(videos, log_dir):
    final = app.run_video(videos["static"], display=False, log_dir=log_dir, save_report=False)
    assert final["status"] == risk.FAILED
    assert flagged(final, "Frozen")


def test_S02_handheld_photo_attack_is_rejected(videos, log_dir):
    final = app.run_video(videos["handheld"], display=False, log_dir=log_dir, save_report=False)
    assert final["status"] == risk.FAILED
    assert not flagged(final, "Frozen")        # it moves, so only the challenge catches it


def test_S03_spliced_video_is_flagged(videos, log_dir):
    final = app.run_video(videos["spliced"], display=False, log_dir=log_dir, save_report=False)
    assert final["status"] == risk.FAILED
    assert flagged(final, "Scene cut")


def test_S04_wrong_direction_fails():
    challenge = {"type": "TURN_LEFT", "target": 1, "label": "left"}
    evaluator = liveness.ChallengeEvaluator(challenge, BASELINE, 0.0)
    outcome = "IN_PROGRESS"
    for number in range(60):
        measures = {"ear": 0.30, "mar": 0.02, "yaw": 0.72, "shape": 1.10}     # turned RIGHT
        outcome = evaluator.update(measures, number / 30.0)
        if outcome != "IN_PROGRESS":
            break
    assert outcome == "FAILED" and "WRONG" in evaluator.result["reason"]


def test_S05_replay_of_constantly_moving_person_is_rejected():
    """A recorded video of somebody who blinks, opens the mouth and shakes the
    head all the time must not pass: it cannot follow the random order."""
    passed = 0
    for _ in range(10):
        session = helpers.run_simulated_session("always_moving")
        passed += session.final["status"] == risk.PASSED
    assert passed == 0


def test_S06_tilting_a_photo_is_not_counted_as_blink():
    challenge = {"type": "BLINK", "target": 2, "label": "blink"}
    evaluator = liveness.ChallengeEvaluator(challenge, BASELINE, 0.0)
    for number in range(150):
        now = number / 30.0
        tilted = (now % 0.8) < 0.2
        # eyes look "closed" but the whole face got shorter too (shape 0.85 < 0.88 * 1.10)
        measures = {"ear": 0.10 if tilted else 0.30, "mar": 0.02, "yaw": 0.50,
                    "shape": 0.85 if tilted else 1.10}
        evaluator.update(measures, now)
    assert evaluator.blink_count == 0


def test_S07_second_face_fails_even_if_challenges_pass():
    session = helpers.run_simulated_session("two_faces")
    assert all(r["passed"] for r in session.results)
    assert session.final["status"] == risk.FAILED
    assert flagged(session.final, "Second face")


def test_S08_frozen_feed_fails_even_if_challenges_pass():
    session = helpers.run_simulated_session("cooperative", frozen=True)
    assert session.final["status"] == risk.FAILED
    assert flagged(session.final, "Frozen")


def test_S09_challenges_are_random_and_unpredictable():
    sequences = set()
    for _ in range(300):
        challenges = liveness.generate_challenges(3)
        kinds = [c["type"] for c in challenges]
        assert len(set(kinds)) == 3                         # no repeated challenge
        sequences.add(tuple((c["type"], c["target"]) for c in challenges))
    assert len(sequences) >= 30                             # many different sessions
    assert len({liveness.new_session_id() for _ in range(100)}) == 100


def test_S10_audit_log_detects_tampering(log_dir):
    for number in range(4):
        audit_log.append_entry("sess%d" % number, risk.FAILED, 60, "BLINK:FAIL", "NONE", 9.5, log_dir)
    valid, _ = audit_log.verify_log(log_dir)
    assert valid

    path = os.path.join(log_dir, audit_log.LOG_FILE)
    backup = path + ".bak"
    shutil.copy(path, backup)

    # attack 1: change a FAILED into a PASSED
    log = pd.read_csv(path, dtype=str, keep_default_na=False)
    log.loc[1, "status"] = risk.PASSED
    log.to_csv(path, index=False)
    valid, message = audit_log.verify_log(log_dir)
    assert not valid and "row 2" in message

    # attack 2: delete a row from the middle
    shutil.copy(backup, path)
    log = pd.read_csv(path, dtype=str, keep_default_na=False)
    log.drop(index=1).to_csv(path, index=False)
    valid, message = audit_log.verify_log(log_dir)
    assert not valid and "chain broken" in message


def test_S11_lockout_after_repeated_failures(log_dir):
    for number in range(config.MAX_FAILED_ATTEMPTS - 1):
        audit_log.append_entry("f%d" % number, risk.FAILED, 60, "BLINK:FAIL", "NONE", 9.0, log_dir)
    assert audit_log.lockout_remaining(log_dir) == 0
    audit_log.append_entry("f-last", risk.FAILED, 60, "BLINK:FAIL", "NONE", 9.0, log_dir)
    assert audit_log.lockout_remaining(log_dir) > 0
    # after the lockout time has passed the user may try again
    import time
    assert audit_log.lockout_remaining(log_dir, now=time.time() + config.LOCKOUT_SECONDS + 5) == 0


def test_S12_no_image_or_video_is_stored(videos, tmp_path):
    logs, reports = str(tmp_path / "l"), str(tmp_path / "r")
    app.run_video(videos["handheld"], display=False, log_dir=logs, report_dir=reports)
    saved = os.listdir(logs) + os.listdir(reports)
    assert saved, "nothing was written"
    for name in saved:
        assert not name.lower().endswith((".mp4", ".avi", ".jpg", ".jpeg", ".bmp"))
    # the only PNG is the chart drawn by matplotlib; the CSV holds numbers only
    table = pd.read_csv([os.path.join(reports, n) for n in os.listdir(reports) if n.endswith(".csv")][0])
    assert {"time", "ear", "yaw", "mar", "frame_diff"} <= set(table.columns)


def test_S13_calibration_rejects_a_moving_or_turned_head():
    still = [0.50 + 0.005 * np.sin(i) for i in range(60)]
    moving = [0.50 + 0.20 * np.sin(i / 5.0) for i in range(60)]
    turned = [0.70] * 60
    closed_mouth = [0.02] * 60
    assert liveness.calibration_is_stable(still, closed_mouth)
    assert not liveness.calibration_is_stable(moving, closed_mouth)
    assert not liveness.calibration_is_stable(turned, closed_mouth)
    assert not liveness.calibration_is_stable(still, [0.6] * 60)          # mouth open
    session = helpers.run_simulated_session("always_moving")
    assert "Calibration failed" in session.error


def test_S14_blink_already_in_progress_is_not_counted():
    challenge = {"type": "BLINK", "target": 1, "label": "blink"}
    evaluator = liveness.ChallengeEvaluator(challenge, BASELINE, 0.0)
    for number in range(30):
        closed = number < 4                                    # eyes were closed BEFORE the request
        evaluator.update({"ear": 0.08 if closed else 0.30, "mar": 0.02, "yaw": 0.5, "shape": 1.1},
                         number / 30.0)
    assert evaluator.blink_count == 0


# =========================================================================
# Unit tests
# =========================================================================
def test_U01_measurements_match_known_geometry():
    points = helpers.make_landmarks(ear=0.31, mar=0.45, yaw=0.30, shape=1.2)
    measures = liveness.measure_face(points, mirrored=True)
    assert measures["ear"] == pytest.approx(0.31, abs=0.01)
    assert measures["mar"] == pytest.approx(0.45, abs=0.01)
    assert measures["yaw"] == pytest.approx(0.30, abs=0.01)
    assert measures["shape"] == pytest.approx(1.2, abs=0.01)
    assert liveness.measure_face(points, mirrored=False)["yaw"] == pytest.approx(0.70, abs=0.01)


def test_U02_baseline_adapts_to_the_user_and_ignores_a_blink():
    ears = [0.24] * 50 + [0.07] * 5                        # a blink during calibration
    baseline = liveness.build_baseline(ears, [0.52] * 55, [1.1] * 55)
    assert baseline["ear"] == pytest.approx(0.24)
    assert baseline["ear_threshold"] == pytest.approx(0.24 * config.EAR_CLOSED_FACTOR)


def test_U03_long_eye_closure_is_not_a_blink():
    challenge = {"type": "BLINK", "target": 1, "label": "blink"}
    evaluator = liveness.ChallengeEvaluator(challenge, BASELINE, 0.0)
    for number in range(120):
        now = number / 30.0
        closed = 0.5 <= now < 2.5                           # eyes shut for 2 seconds
        evaluator.update({"ear": 0.08 if closed else 0.30, "mar": 0.02, "yaw": 0.5, "shape": 1.1}, now)
    assert evaluator.blink_count == 0


def test_U04_frame_level_measures():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (128, 128)).astype(np.uint8)
    import cv2
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3)
    assert video_analysis.sharpness(sharp) > video_analysis.sharpness(blurred) * 10

    plain = np.clip(128 + rng.normal(0, 12, (128, 128)), 0, 255)
    ys, xs = np.indices(plain.shape)
    striped = plain + 20 * np.sin(2 * np.pi * (xs * 0.8 + ys * 0.6) / 3.3)   # screen-like pattern
    assert video_analysis.moire_peak(plain) < config.MOIRE_PEAK_LIMIT
    assert video_analysis.moire_peak(striped) > config.MOIRE_PEAK_LIMIT

    white = np.full((128, 128), 255, dtype=np.uint8)
    assert video_analysis.glare_ratio(white) == 1.0


def test_U05_risk_rules():
    ok = {"type": "BLINK", "label": "blink", "passed": True, "reason": "", "time_taken": 1.0}
    bad = dict(ok, passed=False, reason="Time limit exceeded")

    def indicator(weight, strong, is_flagged):
        return {"name": "x", "kind": "frame", "value": 1.0, "limit": 1.0, "flagged": is_flagged,
                "weight": weight, "strong": strong, "explanation": ""}

    assert risk.assess([ok, ok, ok], [indicator(15, False, False)], 3)["status"] == risk.PASSED
    assert risk.assess([ok, ok, ok], [indicator(15, False, True)], 3)["status"] == risk.PASSED      # one weak flag
    assert risk.assess([ok, ok, ok], [indicator(15, False, True), indicator(15, False, True)], 3)["status"] == risk.REVIEW
    assert risk.assess([ok, ok, ok], [indicator(30, False, True)], 3)["status"] == risk.REVIEW
    assert risk.assess([ok, ok, ok], [indicator(50, True, True)], 3)["status"] == risk.FAILED       # strong flag
    assert risk.assess([ok, bad], [], 3)["status"] == risk.FAILED                                   # failed challenge
    assert risk.assess([ok, ok], [], 3)["status"] == risk.FAILED                                    # not all attempted
    assert risk.assess([ok, ok, ok], [], 3, "Camera stream stopped")["status"] == risk.FAILED       # session error
    assert risk.assess([ok, bad], [indicator(50, True, True)], 3)["risk_score"] == 100              # capped at 100


def test_U06_statistics_report(log_dir, tmp_path):
    audit_log.append_entry("a", risk.PASSED, 0, "BLINK:PASS;TURN_LEFT:PASS;OPEN_MOUTH:PASS", "NONE", 12.0, log_dir)
    audit_log.append_entry("b", risk.FAILED, 60, "BLINK:PASS;TURN_LEFT:FAIL", "NONE", 9.0, log_dir)
    path, text = report.save_statistics(log_dir, str(tmp_path / "reports"))
    assert os.path.isfile(path)
    assert "Sessions: 2" in text
    table = report.challenge_table(audit_log.read_log(log_dir))
    assert table.groupby("challenge")["passed"].mean()["TURN_LEFT"] == 0.5
