"""
MODULE 6 (part B) - REPORTING

Job:    turn the numbers of a session into something a person can inspect.
        1. save_session_report() - CSV of per-frame numbers + a chart (PNG)
        2. save_statistics()     - dashboard over ALL sessions in the audit log

Uses pandas (tables) and matplotlib (charts). Only numbers are saved - the
report never contains a picture of the user.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # draw to a file, do not open a window
import matplotlib.pyplot as plt

from . import config
from . import audit_log

COLOUR = {"VERIFICATION PASSED": "#2e9e4f", "VERIFICATION FAILED": "#d64545",
          "MANUAL REVIEW REQUIRED": "#e0a020"}
PHASE_SHADE = {"BLINK": "#4c78a8", "TURN_LEFT": "#f58518", "TURN_RIGHT": "#54a24b",
               "OPEN_MOUTH": "#b279a2"}


def _shade_challenges(axis, frames):
    """Colour the background of the time periods in which a challenge was active."""
    active = frames[frames["challenge"] != ""]
    if active.empty:
        return
    block = (frames["challenge"] != frames["challenge"].shift()).cumsum()   # group id for each run
    for _, part in active.groupby(block[active.index]):
        kind = part["challenge"].iloc[0]
        axis.axvspan(part["time"].iloc[0], part["time"].iloc[-1],
                     color=PHASE_SHADE.get(kind, "grey"), alpha=0.15, label=kind)


def save_session_report(session, report_dir=config.REPORT_DIR):
    """Write <session_id>.csv and <session_id>.png. Returns the PNG path."""
    os.makedirs(report_dir, exist_ok=True)
    final = session.final
    frames = pd.DataFrame(session.frame_records)
    if frames.empty:
        return None

    csv_path = os.path.join(report_dir, "session_%s.csv" % session.session_id)
    frames.to_csv(csv_path, index=False)

    baseline = final["baseline"] or {"ear": np.nan, "yaw": 0.5, "ear_threshold": np.nan}
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    figure.suptitle("%s   |   risk score %d (%s)   |   session %s"
                    % (final["status"], final["risk_score"], final["risk_level"], session.session_id),
                    fontsize=14, fontweight="bold", color=COLOUR.get(final["status"], "black"))

    # 1. eye aspect ratio (blinks appear as sharp dips)
    axis = axes[0, 0]
    axis.plot(frames["time"], frames["ear"], color="#1f3b57", linewidth=1.2)
    if not np.isnan(baseline["ear_threshold"]):
        axis.axhline(baseline["ear_threshold"], color="#d64545", linestyle="--", linewidth=1,
                     label="closed-eye threshold")
    _shade_challenges(axis, frames)
    axis.set_title("Eye Aspect Ratio (EAR) - blinks are the dips")
    axis.set_xlabel("time (s)"); axis.set_ylabel("EAR")

    # 2. head direction
    axis = axes[0, 1]
    axis.plot(frames["time"], frames["yaw"] - baseline["yaw"], color="#1f3b57", linewidth=1.2)
    axis.axhline(-config.TURN_THRESHOLD, color="#f58518", linestyle="--", linewidth=1, label="left threshold")
    axis.axhline(config.TURN_THRESHOLD, color="#54a24b", linestyle="--", linewidth=1, label="right threshold")
    _shade_challenges(axis, frames)
    axis.set_title("Head turn (nose offset from centre)")
    axis.set_xlabel("time (s)"); axis.set_ylabel("yaw offset  (- left / + right)")

    # 3. mouth opening + frame-to-frame change
    axis = axes[1, 0]
    axis.plot(frames["time"], frames["mar"], color="#b279a2", linewidth=1.2, label="mouth ratio (MAR)")
    axis.axhline(config.MAR_OPEN_THRESHOLD, color="#b279a2", linestyle="--", linewidth=1)
    axis.set_xlabel("time (s)"); axis.set_ylabel("MAR")
    twin = axis.twinx()
    twin.plot(frames["time"], frames["frame_diff"], color="#999999", linewidth=0.8, label="frame change")
    twin.set_ylabel("frame-to-frame change")
    axis.set_title("Mouth opening and frame-to-frame change")

    # 4. video indicators: value as a percentage of its limit
    axis = axes[1, 1]
    names, ratios, colours = [], [], []
    for indicator in final["indicators"]:
        value, limit = indicator["value"], indicator["limit"]
        if np.isnan(value):
            ratio = 0.0
        elif indicator["name"].startswith("Blurry"):
            ratio = limit / max(value, 1e-6)       # for sharpness, LOW is bad
        else:
            ratio = value / limit if limit else 0.0
        names.append(indicator["name"])
        ratios.append(min(ratio, 2.0) * 100)
        colours.append("#d64545" if indicator["flagged"] else "#2e9e4f")
    axis.barh(names, ratios, color=colours)
    axis.axvline(100, color="black", linestyle="--", linewidth=1)
    axis.set_xlim(0, 200)
    axis.set_xlabel("% of limit (100 % or more = flagged)")
    axis.set_title("Video analysis indicators")
    axis.invert_yaxis()

    for axis in (axes[0, 0], axes[0, 1]):
        handles, labels = axis.get_legend_handles_labels()
        unique = dict(zip(labels, handles))                 # remove repeated labels
        axis.legend(unique.values(), unique.keys(), fontsize=7, loc="lower left", framealpha=0.85)
        axis.grid(alpha=0.3)
    axes[1, 0].grid(alpha=0.3)

    figure.tight_layout(rect=(0, 0, 1, 0.95))
    png_path = os.path.join(report_dir, "session_%s.png" % session.session_id)
    figure.savefig(png_path, dpi=110)
    plt.close(figure)
    return png_path


def challenge_table(log):
    """Split 'BLINK:PASS;TURN_LEFT:FAIL' into one row per challenge (pandas)."""
    rows = []
    for text in log["challenges"]:
        for item in str(text).split(";"):
            if ":" in item:
                kind, outcome = item.split(":")
                rows.append({"challenge": kind, "passed": outcome == "PASS"})
    return pd.DataFrame(rows, columns=["challenge", "passed"])


def save_statistics(log_dir=config.LOG_DIR, report_dir=config.REPORT_DIR):
    """Dashboard over the whole audit log. Returns (png_path, text_summary)."""
    log = audit_log.read_log(log_dir)
    if log.empty:
        return None, "The audit log is empty - run some sessions first."
    os.makedirs(report_dir, exist_ok=True)
    log["risk_score"] = pd.to_numeric(log["risk_score"])
    log["duration_s"] = pd.to_numeric(log["duration_s"])

    status_counts = log["status"].value_counts()
    challenges = challenge_table(log)
    success = challenges.groupby("challenge")["passed"].mean() * 100 if not challenges.empty else pd.Series(dtype=float)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    figure.suptitle("LiveGuard - statistics of %d sessions" % len(log), fontsize=14, fontweight="bold")

    axes[0].bar(status_counts.index, status_counts.values,
                color=[COLOUR.get(s, "grey") for s in status_counts.index])
    axes[0].set_title("Sessions by final status")
    axes[0].tick_params(axis="x", labelsize=7)

    if not success.empty:
        axes[1].bar(success.index, success.values, color="#4c78a8")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Challenge completion rate (%)")
    axes[1].tick_params(axis="x", labelsize=8)

    axes[2].hist(log["risk_score"], bins=range(0, 111, 10), color="#1f3b57", edgecolor="white")
    axes[2].axvline(config.RISK_REVIEW_SCORE, color="#e0a020", linestyle="--", label="review")
    axes[2].axvline(config.RISK_FAIL_SCORE, color="#d64545", linestyle="--", label="fail")
    axes[2].set_title("Risk score distribution")
    axes[2].legend(fontsize=8)

    figure.tight_layout(rect=(0, 0, 1, 0.93))
    png_path = os.path.join(report_dir, "statistics.png")
    figure.savefig(png_path, dpi=110)
    plt.close(figure)

    lines = ["Sessions: %d" % len(log)]
    for status, count in status_counts.items():
        lines.append("  %-24s %3d  (%.0f %%)" % (status, count, 100.0 * count / len(log)))
    lines.append("Average risk score: %.1f" % log["risk_score"].mean())
    lines.append("Average session time: %.1f s" % log["duration_s"].mean())
    for kind, rate in success.items():
        lines.append("  %-12s completion rate %.0f %%" % (kind, rate))
    return png_path, "\n".join(lines)
