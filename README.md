# Eye-Blink & Fatigue Tracker

Real-time blink detection and fatigue scoring using an iPhone (or any webcam)
as the camera. Built with MediaPipe Face Landmarker and OpenCV.

## Features

- EAR-based blink detection via MediaPipe face landmarks
- Rolling 60-second blink-rate classification (Normal / Mild / Moderate / Severe)
- Combined 0–100 fatigue score (blink rate + time since break + session length)
- 20-20-20 rule reminders, long-break reminders, force-break alerts
- PERCLOS-based drowsiness indicator
- Live HUD overlay + 30-second blink history bar chart
- Voice alerts via `pyttsx3`

---

## Requirements

- **Windows 10 / 11**
- **Python 3.10 or 3.11** (MediaPipe does not yet fully support 3.12+)
- An iPhone running the **iVCam** app, or any USB / built-in webcam

---

## Setup

### 1. Install Python

Download Python 3.10 or 3.11 from <https://www.python.org/downloads/>.
During install, tick **"Add Python to PATH"**.

### 2. Unzip the project

Extract the folder somewhere simple, e.g. `C:\BME_PR`.

The folder should contain:

```
BME_PR/
├── eye_blink_fatigue_tracker.py
├── camera_scan.py
├── requirements.txt
├── README.md
└── models/
    └── face_landmarker.task
```

### 3. Create a virtual environment

Open a terminal in the project folder:

```bash
python -m venv eyevenv
eyevenv\Scripts\activate
```

You should see `(eyevenv)` at the start of your prompt.

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Set up the iPhone camera (one-time)

1. Install **iVCam** on the iPhone (App Store, free)
2. Install the **iVCam** Windows client: <https://www.e2esoft.com/ivcam/>
3. Plug the iPhone into the PC via USB and tap **Trust** on the phone
4. Open the iVCam app on the iPhone **before** running the script

> Alternative: a built-in laptop webcam works too — the script will fall back
> to it automatically if no iPhone camera is found.

---

## Run

With the virtual environment active:

```bash
python eye_blink_fatigue_tracker.py
```

### Hotkeys

| Key | Action |
|-----|--------|
| `S` | Stop tracking + show session summary |
| `R` | Reset session stats |
| `B` | Mark a break taken (resets break timers) |
| `Q` | Quit |

---

## Troubleshooting

**No camera detected / black window:**

Run the diagnostic to see which camera indices are visible to OpenCV:

```bash
python camera_scan.py
```

Send the output to whoever set this up.

**`mediapipe` install fails:**

You are probably on Python 3.12+. Install Python 3.10 or 3.11 and recreate
the virtual environment.

**Voice alerts don't play:**

`pyttsx3` uses the Windows SAPI5 voices. Check Windows Settings → Time & Language → Speech.
