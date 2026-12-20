"""
AUDIT LOG - a tamper-evident record of every verification attempt.

Why:  a security system must be able to prove afterwards what happened
      (accountability), and nobody should be able to quietly change a
      "FAILED" into a "PASSED" (integrity).

How:  every row stores an HMAC-SHA256 code calculated from
            secret key + the previous row's code + this row's data
      so the rows form a chain. If any old row is edited or removed from the
      middle, its code (and every code after it) no longer matches, and
      verify_log() reports the exact row.

Privacy: only numbers and text are stored. No image or video is ever saved.

Uses: hashlib / hmac / secrets / csv (Python standard library) and pandas.
"""

import os
import csv
import hmac
import time
import hashlib
import secrets
from datetime import datetime

import pandas as pd

from . import config

LOG_FILE = "audit_log.csv"
KEY_FILE = "secret.key"
DATA_COLUMNS = ["seq", "time", "epoch", "session_id", "status", "risk_score",
                "challenges", "flags", "duration_s"]
ALL_COLUMNS = DATA_COLUMNS + ["prev_mac", "mac"]
FIRST_PREV = "0" * 64        # "previous code" used by the very first row


def _load_key(log_dir):
    """Read the secret key, or create a new random one on first use."""
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, KEY_FILE)
    if not os.path.isfile(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))        # 256-bit random key
    with open(path) as f:
        return bytes.fromhex(f.read().strip())


def _mac(key, prev_mac, row):
    """HMAC-SHA256 over the previous code and this row's data."""
    message = prev_mac + "|" + "|".join(str(row[c]) for c in DATA_COLUMNS)
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).hexdigest()


def read_log(log_dir=config.LOG_DIR):
    """Load the log as a pandas DataFrame (all columns kept as text)."""
    path = os.path.join(log_dir, LOG_FILE)
    if not os.path.isfile(path):
        return pd.DataFrame(columns=ALL_COLUMNS)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def append_entry(session_id, status, risk_score, challenges, flags, duration,
                 log_dir=config.LOG_DIR):
    """Add one session to the end of the chain."""
    key = _load_key(log_dir)
    log = read_log(log_dir)
    prev_mac = log["mac"].iloc[-1] if len(log) else FIRST_PREV

    row = {
        "seq": len(log) + 1,
        "time": datetime.now().isoformat(timespec="seconds"),
        "epoch": int(time.time()),
        "session_id": session_id,
        "status": status,
        "risk_score": int(risk_score),
        "challenges": challenges,       # e.g. "BLINK:PASS;TURN_LEFT:FAIL"
        "flags": flags,                 # names of flagged video indicators
        "duration_s": "%.1f" % duration,
    }
    row["prev_mac"] = prev_mac
    row["mac"] = _mac(key, prev_mac, row)

    path = os.path.join(log_dir, LOG_FILE)
    is_new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ALL_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return row


def verify_log(log_dir=config.LOG_DIR):
    """Re-calculate every code. Returns (is_valid, message)."""
    log = read_log(log_dir)
    if len(log) == 0:
        return True, "Log is empty."
    key = _load_key(log_dir)

    prev_mac = FIRST_PREV
    for position, row in enumerate(log.to_dict("records"), start=1):
        if row["prev_mac"] != prev_mac:
            return False, "TAMPERED: chain broken at row %d (a row was removed or reordered)." % position
        expected = _mac(key, prev_mac, row)
        # compare_digest avoids leaking information through timing
        if not hmac.compare_digest(expected, row["mac"]):
            return False, "TAMPERED: row %d was modified (session %s)." % (position, row["session_id"])
        prev_mac = row["mac"]
    return True, "Log is intact: all %d entries verified." % len(log)


def lockout_remaining(log_dir=config.LOG_DIR, now=None):
    """Seconds the user still has to wait after too many failures (0 = free).

    Without this an attacker could simply retry until the random challenges
    happen to match a recorded video (a brute-force attack).
    """
    if not config.LOCKOUT_ENABLED:
        return 0
    log = read_log(log_dir)
    if len(log) == 0:
        return 0
    now = time.time() if now is None else now

    log["epoch"] = pd.to_numeric(log["epoch"])
    recent = log[log["epoch"] >= now - config.LOCKOUT_WINDOW_SECONDS]

    # count failures in a row, starting from the newest attempt
    failures = 0
    for status in reversed(recent["status"].tolist()):
        if "FAILED" not in status:
            break
        failures += 1
    if failures < config.MAX_FAILED_ATTEMPTS:
        return 0

    wait = recent["epoch"].iloc[-1] + config.LOCKOUT_SECONDS - now
    return max(0, int(round(wait)))
