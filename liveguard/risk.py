"""
MODULE 5 - RISK ASSESSMENT

Job:    combine the liveness results (Module 3) and the video indicators
        (Module 4) into ONE decision with reasons.
Input:  list of challenge results, list of indicators, optional session error.
Output: {status, risk_score, risk_level, reasons}

The rules are deliberately simple and written out in full so that anybody can
read WHY a decision was made (transparency). The score is a rule-based number
from 0 to 100. It is NOT a probability of fraud.

    Rule 1  session error (no face, tracking lost ...)      -> FAILED
    Rule 2  any challenge failed or not completed           -> FAILED
    Rule 3  any STRONG video indicator flagged              -> FAILED
    Rule 4  risk score >= RISK_FAIL_SCORE                   -> FAILED
    Rule 5  risk score >= RISK_REVIEW_SCORE                 -> MANUAL REVIEW
    Rule 6  otherwise                                       -> PASSED

"Fail closed": whenever something is missing or unclear the system does NOT
pass the user.
"""

from . import config

PASSED = "VERIFICATION PASSED"
FAILED = "VERIFICATION FAILED"
REVIEW = "MANUAL REVIEW REQUIRED"


def assess(challenge_results, indicators, planned_challenges, session_error=None):
    reasons = []      # list of (outcome, text); outcome is "OK", "FAIL", "WARN" or "INFO"
    score = 0

    # ---- liveness part ----------------------------------------------------
    challenges_ok = True
    for result in challenge_results:
        if result["passed"]:
            reasons.append(("OK", "%s - done in %.1f s" % (result["label"], result["time_taken"])))
        else:
            challenges_ok = False
            reasons.append(("FAIL", "%s - %s" % (result["label"], result["reason"])))

    not_attempted = planned_challenges - len(challenge_results)
    if not_attempted > 0:
        challenges_ok = False
        reasons.append(("INFO", "%d challenge(s) were not attempted" % not_attempted))

    if session_error:
        challenges_ok = False
        reasons.append(("FAIL", session_error))

    if not challenges_ok:
        score += config.WEIGHT_CHALLENGE_FAILED

    # ---- video analysis part ----------------------------------------------
    strong_flag = False
    for indicator in indicators:
        if indicator["flagged"]:
            score += indicator["weight"]
            if indicator["strong"]:
                strong_flag = True
            reasons.append(("WARN", "%s (+%d risk)" % (indicator["name"], indicator["weight"])))
    if not any(indicator["flagged"] for indicator in indicators):
        reasons.append(("OK", "Video analysis: no suspicious indicators"))

    score = min(score, 100)

    # ---- decision rules ----------------------------------------------------
    if not challenges_ok:
        status = FAILED                                   # rules 1 and 2
    elif strong_flag:
        status = FAILED                                   # rule 3
    elif score >= config.RISK_FAIL_SCORE:
        status = FAILED                                   # rule 4
    elif score >= config.RISK_REVIEW_SCORE:
        status = REVIEW                                   # rule 5
    else:
        status = PASSED                                   # rule 6

    if score >= config.RISK_FAIL_SCORE:
        level = "HIGH"
    elif score >= config.RISK_REVIEW_SCORE:
        level = "MEDIUM"
    else:
        level = "LOW"

    return {"status": status, "risk_score": score, "risk_level": level, "reasons": reasons}
