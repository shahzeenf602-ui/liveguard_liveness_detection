# LiveGuard — Liveness Detection and Video Manipulation Analysis System

Information Security semester project · BS Artificial Intelligence, 4th semester · University of Sargodha

LiveGuard checks that a **real, live person** is in front of the camera before a system trusts a face.
It combines two things:

1. **Active liveness check (challenge–response).** The system asks for three random actions
   (blink 2–3 times, turn head left, turn head right, open mouth) in a random order, after random delays.
   A photo or a pre-recorded video cannot know what will be asked.
2. **Passive video analysis.** While the user acts, the video itself is checked for frozen frames,
   scene cuts, a second face, blur, glare and screen patterns.

A transparent rule-based **risk assessment** combines both into
`VERIFICATION PASSED`, `VERIFICATION FAILED` or `MANUAL REVIEW REQUIRED`, with a reason for every check.
Every attempt is written to a **tamper-evident audit log** (HMAC-SHA256 chain), and repeated failures cause a **lockout**.

> Academic prototype. It is not a certified identity-verification product and does not claim to detect every spoof or deepfake.

## What it uses

| Purpose | Tool |
|---|---|
| Camera, image processing, user interface | OpenCV |
| Face landmarks (478 points) | MediaPipe Face Landmarker (the only pre-trained model) |
| All measurements and video checks | NumPy |
| Audit log table, statistics | pandas |
| Session charts, diagrams | matplotlib |
| Random challenges, HMAC, keys | Python standard library (`secrets`, `hmac`, `hashlib`) |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The face-landmark model `models/face_landmarker.task` is included in the repository
(source: Google MediaPipe, Apache-2.0).

## Run

```powershell
.\.venv\Scripts\python.exe main.py                      # live verification with the webcam
.\.venv\Scripts\python.exe main.py --video clip.mp4     # test with a recorded video (replay attack)
.\.venv\Scripts\python.exe main.py --verify-log         # check the audit log for tampering
.\.venv\Scripts\python.exe main.py --stats              # statistics and chart of all sessions
.\.venv\Scripts\python.exe tools\camera_check.py        # 4-second camera and lighting check
.\.venv\Scripts\python.exe -m pytest -v                 # 31 automatic tests
```

Keys in the window: `SPACE` start · `R` retry · `V` verify audit log · `Q` quit.

## How it is organised

| File | Module of the architecture |
|---|---|
| `liveguard/input_module.py` | 1. Input Module — camera / video, resize, mirror, camera errors |
| `liveguard/face_tracker.py` | 2. Face Detection and Tracking — landmarks, face box, face count |
| `liveguard/liveness.py` | 3. Liveness Verification — EAR / MAR / yaw, random challenges, evaluation |
| `liveguard/video_analysis.py` | 4. Video Analysis — temporal and frame-level indicators |
| `liveguard/risk.py` | 5. Risk Assessment — decision rules and risk score |
| `liveguard/ui.py`, `liveguard/report.py` | 6. User Interface and Reporting |
| `liveguard/session.py` | State machine that connects modules 2–5 for one attempt |
| `liveguard/audit_log.py` | HMAC-chained audit log and lockout |
| `liveguard/config.py` | Every threshold in one place |
| `tests/` | Automatic tests, including simulated attacks |
| `docs/` | Report, diagrams, screenshots |

```mermaid
flowchart LR
    U([User]) -->|starts, acts| M1[1 Input Module]
    M1 -->|frames| M2[2 Face Detection and Tracking]
    M2 -->|landmarks, status| M3[3 Liveness Verification]
    M1 -->|frames| M4[4 Video Analysis]
    M2 -->|face box, face count| M4
    M3 -->|challenge results| M5[5 Risk Assessment]
    M4 -->|indicators| M5
    M5 -->|status, score, reasons| M6[6 User Interface and Reporting]
    M5 -->|signed entry| LOG[(Audit log)]
    M6 -->|instructions, result| U
```

```mermaid
sequenceDiagram
    actor User
    participant System as LiveGuard
    participant Log as Audit log
    User->>System: press SPACE
    System->>Log: lockout check (recent failures)
    System->>System: new session id + 3 random challenges (secrets)
    System->>User: "look straight" (calibration, head must be still)
    loop 3 challenges
        System->>User: random delay, then instruction + 7 s timer
        User->>System: performs the action
        System->>System: evaluate (correct, in time, no wrong action)
    end
    System->>System: video indicators + risk rules
    System->>Log: append entry with HMAC of previous entry
    System->>User: PASSED / FAILED / MANUAL REVIEW + reasons
```

## Security design in one table

| Threat | Control |
|---|---|
| Printed photo / photo on a phone | Blink, mouth and turn challenges; flat photos have no nose depth; photo-tilt guard |
| Still image or frozen virtual camera | Frozen-frame indicator (strong → fail) |
| Replay of a recorded video | Random order, random blink count, random delay (`secrets`), wrong-action rules, still-head calibration |
| Edited / spliced clip | Scene-cut and face-jump indicator |
| Swapping the person mid-session | Tracking-loss timeout, second-face indicator |
| Retrying until the challenges match | Lockout after 3 consecutive failures |
| Editing the log to hide a failure | HMAC-SHA256 chain, `--verify-log` |
| Leak of biometric data | No image or video is stored — only numbers |

## Test results

`python -m pytest -v` → **31 passed**. The suite covers the ten scenarios of the proposal (T-01…T-10),
fourteen security tests (photo, frozen feed, spliced video, wrong direction, replay of a constantly moving person,
photo tilting, second face, log tampering, lockout, no stored images, moving-head calibration, blink already in progress) and unit tests of the maths and rules.

## Known limitations

- Thresholds were tuned on a small set of conditions; poor light, strong glasses glare or a very low frame rate can cause false rejections.
- The passive indicators are simple; a high-quality real-time deepfake or a 3-D mask is out of scope.
- The software trusts the camera driver: a virtual camera that injects a live, interactive deepfake is not detected.
- LiveGuard proves *liveness*, not *identity* — it does not match the face to a person.
- The audit-log chain detects edits and deletions inside the log, but not removal of the newest entries; the key is stored on the same machine.

## Documents

- `docs/LiveGuard_Project_Report.docx` / `.pdf` — the project report (design, implementation, tasks performed, testing, limitations).
- `docs/LiveGuard_Presentation.pptx` — 13 slides with speaker notes.
- The report and presentation are included as finished files; rebuild scripts are not included in this archive.

## Diagrams

- The diagrams folder is not included in this archive.
- The editable draw.io diagrams are not included in this archive.
