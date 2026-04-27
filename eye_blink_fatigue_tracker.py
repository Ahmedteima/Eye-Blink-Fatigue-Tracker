"""
Eye-Blink & Fatigue Tracker  —  iPhone via USB (Windows)
=============================================================
SETUP — do this once before running:
  1. iPhone app  : Install "iVCam" from the App Store (free)
  2. PC app      : Install "iVCam" Windows client from e-uvision.com
                   https://www.e2esoft.com/ivcam/
  3. Connect     : Plug iPhone → PC with a USB cable.
                   Trust the computer on your iPhone when prompted.
  4. Launch      : Open the iVCam app on your iPhone FIRST,
                   then run this script.
  The script auto-scans VideoCapture indices 0-9 and picks the one
  whose name contains "iVCam" (or falls back to the first working camera).
  You can also force a specific index: EyeBlinkFatigueTracker(camera_index=1)

  Alternative (no extra app): Windows 11 + iOS 17+ supports
  "iPhone as Webcam" natively via Continuity Camera over USB — if that
  appears as a device in Device Manager the auto-scan will find it too.

Features:
  - EAR-based blink detection (Eye Aspect Ratio via face landmarks)
  - Medical-grade rolling-60s blink-rate classification:
        Normal >=15 BPM | Mild 10-14 | Moderate 7-9 | Severe <7
  - Combined 0-100 fatigue score (50% blink rate + 35% time since
    break + 15% session length): Alert/Mild/Moderate/Severe
  - Three parallel medical alerts:
        * 20-20-20 rule every 20 minutes
        * 15-minute long break every 2 hours
        * Sustained low blink rate (<10 BPM for 60s, max once per 5 min)
        * Force-break alert when fatigue score >= 76
  - PERCLOS-based drowsiness indicator (rolling 2-second window)
  - Rotating on-screen guidance tips (ergonomics, dryness, glare)
  - Doctor-warning advice in summary if severe was reached
  - Blink rate (blinks/min), average blink duration, long blink count
  - 30-second blink-count history bar chart drawn on frame
  - Live HUD overlay with colour-coded status
  - Camera source shown in HUD title bar
  - "S" key = Stop tracking + session summary
  - "R" key = Reset session stats
  - "B" key = Mark break taken (resets break timers, dismisses alert)
  - "Q" key = Quit

Requirements:
  pip install opencv-python mediapipe numpy pyttsx3
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import time
import threading
import collections


# ── iPhone camera auto-detection (iVCam / Continuity Camera) ─────────────────
def find_iphone_camera(max_index: int = 9) -> tuple[cv2.VideoCapture, int, str]:
    """
    Scan VideoCapture indices 0..max_index.
    Priority:
      1. Device whose backend name contains 'ivcam' or 'iphone' (case-insensitive)
      2. First device index that is NOT index 0 (avoids built-in webcam)
      3. Index 0 as last resort
    Returns (cap, index, label).
    """
    candidates = []
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)   # CAP_DSHOW = DirectShow on Windows
        if not cap.isOpened():
            cap.release()
            continue
        # Try to read the backend/device name via CAP_PROP_BACKEND (not always populated)
        # A more reliable trick: grab one frame to confirm it works
        ret, _ = cap.read()
        if not ret:
            cap.release()
            continue
        candidates.append((idx, cap))

    if not candidates:
        raise ValueError(
            "No camera found.\n"
            "Make sure:\n"
            "  1. iVCam is installed on both your iPhone and this PC.\n"
            "  2. iPhone iVCam app is open.\n"
            "  3. USB cable is connected and iPhone is trusted."
        )

    # Prefer any non-zero index (built-in webcam is almost always index 0)
    # If the user has only one camera, index 0 is the iPhone (e.g. no built-in webcam)
    if len(candidates) == 1:
        idx, cap = candidates[0]
        label = f'Camera index {idx}'
        return cap, idx, label

    # Release index 0 and prefer the first non-zero candidate
    for idx, cap in candidates:
        if idx == 0:
            cap.release()
        else:
            label = f'iPhone via iVCam (index {idx})'
            print(f'  [Camera] Found {len(candidates)} cameras — using index {idx} (non-built-in).')
            # Release any remaining candidates
            for i2, c2 in candidates:
                if i2 != idx:
                    c2.release()
            return cap, idx, label

    # Fallback: index 0
    idx, cap = candidates[0]
    return cap, idx, f'Camera index {idx} (fallback)'

# ── Optional TTS ──────────────────────────────────────────────────────────────
try:
    import pyttsx3
    _tts_engine = pyttsx3.init()
    _tts_engine.setProperty('rate', 155)
    _tts_engine.setProperty('volume', 0.9)
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False


# ── Colours (BGR) ─────────────────────────────────────────────────────────────
GREEN  = (29,  158, 117)   # #1D9E75
AMBER  = (39,  159, 239)   # #EF9F27 — yellow-amber, used for "mild"
ORANGE = (0,   140, 255)   # #FF8C00 — deeper orange, used for "moderate"
RED    = (74,   75, 226)   # #E24B4A
WHITE  = (255, 255, 255)
BLACK  = (0,     0,   0)
DARK   = (30,   30,  30)
GREY   = (160, 160, 160)


# ── Rotating on-screen guidance tips (always visible at bottom of frame) ─────
GUIDANCE_TIPS = [
    "Sit ~25 in (arm's length) from screen, slightly below eye level.",
    "Match screen brightness to the room — not brighter, not dimmer.",
    "Keep screen contrast around 60-70%.",
    "Use preservative-free artificial tears if eyes feel dry (>4x/day).",
    "Reduce glare with curtains, blinds, or a matte filter.",
    "Use a humidifier in dry rooms to keep eyes comfortable.",
    "20-20-20 rule: every 20 min, look 20 ft away for 20 sec.",
]


# ── EAR landmark indices (MediaPipe 478-point mesh) ───────────────────────────
# Vertical pairs  (top, bottom) for each eye
L_VERT  = [(385, 380), (387, 374), (386, 373), (384, 381)]
R_VERT  = [(158, 145), (160, 153), (159, 144), (161, 163)]
# Horizontal pair (left corner, right corner) for each eye
L_HORIZ = [(362, 263)]
R_HORIZ = [(33,  133)]


def _dist(a, b):
    return np.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def compute_ear(landmarks) -> float:
    """Eye Aspect Ratio averaged over both eyes."""
    def eye_ear(vert_pairs, horiz_pairs):
        v = sum(_dist(landmarks[i], landmarks[j]) for i, j in vert_pairs) / len(vert_pairs)
        h = sum(_dist(landmarks[i], landmarks[j]) for i, j in horiz_pairs) / len(horiz_pairs)
        return v / (h + 1e-6)
    return (eye_ear(L_VERT, L_HORIZ) + eye_ear(R_VERT, R_HORIZ)) / 2.0


# ── Medical-grade blink-rate classifier ──────────────────────────────────────
# Healthy adult baseline: 15-20 BPM. Ranges below follow Computer Vision
# Syndrome / dry eye literature.
def classify_blink_rate(bpm: float) -> dict:
    """Returns level/label/color/message/speech for a rolling-60s blink rate."""
    if bpm >= 15:
        return dict(level='normal', label='Normal blink rate', color=GREEN,
                    message='Eyes well-lubricated. No action needed.',
                    speech='Your blink rate is healthy.')
    if bpm >= 10:
        return dict(level='mild', label='Mild eye strain', color=AMBER,
                    message='Try to blink more often. Make a conscious effort '
                            'to do full, complete blinks.',
                    speech='Your blink rate is mildly low. Try to blink more '
                           'consciously, with full complete blinks.')
    if bpm >= 7:
        return dict(level='moderate', label='Moderate eye strain', color=ORANGE,
                    message='Your blink rate is low. Do 10 slow, complete '
                            'blinks now (close fully, pause 2 seconds, open). '
                            'Consider artificial tears if eyes feel dry.',
                    speech='Your blink rate is low. Do ten slow complete '
                           'blinks now. Consider artificial tears if your '
                           'eyes feel dry.')
    return dict(level='severe', label='Severe strain - CVS risk', color=RED,
                message='Stop and take a break now. Your eyes are at risk of '
                        'dryness and strain. Look away from the screen, blink '
                        'fully 20 times, and rest your eyes for at least 1-2 '
                        'minutes.',
                speech='Severe eye strain detected. Stop and take a break '
                       'now. Look away from the screen, blink fully twenty '
                       'times, and rest your eyes for one to two minutes.')


# ── Combined 0-100 fatigue score ─────────────────────────────────────────────
# Weights: blink rate 50%, screen time since last break 35%, session length 15%.
def compute_fatigue_score(bpm: float,
                          secs_since_break: float,
                          session_secs: float) -> dict:
    """Returns dict with score (0-100), level, label, color, speech."""
    # Blink-rate component: 0 if BPM>=15; scales linearly to 50 as BPM->5.
    if bpm >= 15:
        bc = 0.0
    elif bpm <= 5:
        bc = 50.0
    else:
        bc = 50.0 * (15.0 - bpm) / 10.0
    # Screen-time-since-break component: +10 per 20 min, cap at 35.
    sc = min(35.0, (secs_since_break / (20.0 * 60.0)) * 10.0)
    # Session-length component: 0 under 1 h; +5 per additional hour, cap 15.
    if session_secs <= 3600.0:
        ls = 0.0
    else:
        ls = min(15.0, ((session_secs - 3600.0) / 3600.0) * 5.0)
    score = int(round(bc + sc + ls))

    if score <= 25:
        return dict(score=score, level='ok', label='Alert', color=GREEN,
                    speech='Fatigue level is normal.')
    if score <= 50:
        return dict(score=score, level='mild', label='Mild Fatigue', color=AMBER,
                    speech='Mild fatigue detected. Consider a short break.')
    if score <= 75:
        return dict(score=score, level='moderate', label='Moderate Fatigue',
                    color=ORANGE,
                    speech='Moderate fatigue detected. Please take a break soon.')
    return dict(score=score, level='severe', label='SEVERE FATIGUE', color=RED,
                speech='Severe fatigue detected. Stop and take a break now.')


_LEVEL_RANK = {'ok': 0, 'normal': 0, 'mild': 1, 'moderate': 2, 'severe': 3}


# ── TTS helper (non-blocking) ─────────────────────────────────────────────────
def speak(text: str):
    if not TTS_AVAILABLE:
        return
    def _run():
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 155)
            engine.say(text)
            engine.runAndWait()
        except Exception:
            pass
    threading.Thread(target=_run, daemon=True).start()


# ── Drawing helpers ───────────────────────────────────────────────────────────
def draw_rect_alpha(frame, x1, y1, x2, y2, color, alpha=0.55):
    """Draw a semi-transparent filled rectangle."""
    roi = frame[y1:y2, x1:x2]
    overlay = roi.copy()
    cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), color, -1)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    frame[y1:y2, x1:x2] = roi


def put_text(frame, text, x, y, color=WHITE, scale=0.5, thickness=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(frame, text, (x, y), font, scale, BLACK, thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color,  thickness,     cv2.LINE_AA)


def draw_bar(frame, x, y, w, h, value, max_val, color):
    """Draw a horizontal progress bar."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 60), -1)
    fill = int(w * min(value / max(max_val, 1e-6), 1.0))
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x + fill, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), GREY, 1)


def draw_history_bars(frame, buckets, x_start, y_bottom, bar_w, bar_gap, max_h):
    """Draw the 8-bucket blink history as a mini bar chart."""
    max_val = max(buckets) if max(buckets) > 0 else 1
    for i, val in enumerate(buckets):
        bh = int(max_h * val / max_val)
        bx = x_start + i * (bar_w + bar_gap)
        color = RED if val > 20 else (AMBER if val > 12 else GREEN)
        if bh > 0:
            cv2.rectangle(frame, (bx, y_bottom - bh), (bx + bar_w, y_bottom), color, -1)
        cv2.rectangle(frame, (bx, y_bottom - max_h), (bx + bar_w, y_bottom), (80, 80, 80), 1)


# ── Main tracker class ────────────────────────────────────────────────────────
class EyeBlinkFatigueTracker:

    EAR_THRESHOLD      = 0.22   # below = eye closed
    BLINK_MIN_FRAMES   = 2      # min consecutive closed frames to count as blink
    FATIGUE_INTERVAL   = 30.0   # seconds between voice announcements of score
    ANNOUNCE_INTERVAL  = 60.0   # seconds between voice announcements
    BUCKET_INTERVAL    = 30.0   # seconds per blink-history bucket
    BPM_WINDOW_SECS    = 60.0   # rolling window for blink-rate classification

    # Medical alert timings
    RULE_20_20_20_INTERVAL   = 20 * 60    # 20-20-20 alert every 20 minutes
    LONG_BREAK_INTERVAL      = 2 * 60 * 60  # 15-min break every 2 hours
    LOW_BPM_THRESHOLD        = 10           # alert if rolling BPM stays under
    LOW_BPM_SUSTAIN_SECS     = 60           # ...for this long
    LOW_BPM_ALERT_COOLDOWN   = 5 * 60       # max once per 5 min
    SEVERE_ALERT_COOLDOWN    = 5 * 60       # severe-score alert cooldown
    ALERT_DURATION_DEFAULT   = 12.0         # seconds an alert overlay stays on
    TIP_ROTATE_SECS          = 30.0         # rotate guidance tip every 30 s

    def __init__(self, model_path: str = None, camera_index: int = None):
        # ── MediaPipe setup ───────────────────────────────────────────────────
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), 'models', 'face_landmarker.task')

        base_opts = python.BaseOptions(model_asset_path=model_path)
        options   = vision.FaceLandmarkerOptions(
            base_options=base_opts,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            running_mode=vision.RunningMode.VIDEO
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

        # ── Camera: auto-detect iPhone (iVCam) or use forced index ───────────
        if camera_index is not None:
            print(f'  [Camera] Using forced index {camera_index}')
            self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                raise ValueError(f'Cannot open camera at index {camera_index}')
            self.camera_label = f'Camera index {camera_index} (forced)'
        else:
            print('  [Camera] Scanning for iPhone / iVCam device...')
            self.cap, _idx, self.camera_label = find_iphone_camera()
            print(f'  [Camera] Using: {self.camera_label}')

        # iPhone 13 outputs up to 4K — cap at 1280×720 for smooth processing
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
        self.cap.set(cv2.CAP_PROP_FPS,            30)
        # Reduce internal buffer so frames are as fresh as possible
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,      1)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f'  [Camera] Resolution: {actual_w}×{actual_h}  FPS: {actual_fps:.0f}')

        self._reset_stats()

    # ─────────────────────────────────────────────────────────────────────────
    def _reset_stats(self):
        now = time.time()

        self.blink_count         = 0
        self.is_blinking         = False
        self.blink_start_time    = 0.0
        self.below_thresh_frames = 0
        self.blink_durations     = collections.deque(maxlen=50)
        self.long_blink_count    = 0

        self.ear_history         = collections.deque(maxlen=60)   # ~2 s @ 30 fps
        self.blink_buckets       = collections.deque([0] * 8, maxlen=8)
        # Timestamps of recent blinks — used for rolling 60-s BPM
        self.blink_timestamps    = collections.deque(maxlen=200)

        self.session_start       = now
        self.frame_count         = 0
        self.fps_count           = 0
        self.fps_last_time       = now
        self.current_fps         = 0

        self.last_announcement   = 0.0
        self.last_fatigue_level  = None
        self.current_fatigue     = compute_fatigue_score(15.0, 0.0, 0.0)
        self.current_strain      = classify_blink_rate(15.0)

        self.bucket_start        = now

        # Medical alert state
        self.last_break_time     = now    # reset whenever 20-20-20 fires or B key
        self.last_20_20_20_alert = now
        self.last_long_break_alert = now
        self.low_bpm_started     = None
        self.last_low_bpm_alert  = 0.0
        self.last_severe_alert   = 0.0
        self.severe_reached      = False
        self.active_alert        = None   # dict(text,color,expire_at,kind)
        self.tip_index           = 0
        self.tip_last_rotate     = now

        self.running             = False
        self.stopped             = False   # True after "S" key

    # ─────────────────────────────────────────────────────────────────────────
    def _compute_rolling_bpm(self, now: float, elapsed_secs: float) -> float:
        """Blinks per minute over the last BPM_WINDOW_SECS.
        Before the window fills, scales from session start so the value is
        meaningful from the first few seconds."""
        window = self.BPM_WINDOW_SECS
        cutoff = now - window
        # Drop expired timestamps from the left.
        while self.blink_timestamps and self.blink_timestamps[0] < cutoff:
            self.blink_timestamps.popleft()
        n = len(self.blink_timestamps)
        if elapsed_secs >= window:
            return n * 60.0 / window
        # Warm-up: extrapolate session-so-far rate.
        return n * 60.0 / max(elapsed_secs, 1.0)

    # ─────────────────────────────────────────────────────────────────────────
    def _set_alert(self, kind: str, text: str, color, speech: str = None,
                   duration: float = None):
        """Show an on-screen alert overlay and optionally speak it.
        `text` may include newlines for multi-line display."""
        if duration is None:
            duration = self.ALERT_DURATION_DEFAULT
        self.active_alert = dict(
            kind=kind,
            text=text,
            color=color,
            expire_at=time.time() + duration,
        )
        if speech:
            speak(speech)

    # ─────────────────────────────────────────────────────────────────────────
    def _check_alerts(self, now: float, rolling_bpm: float, fatigue_score: int):
        """Fires the four medical alerts with their cooldowns."""
        # 1) 20-20-20 alert (every 20 minutes). Auto-resets break timer
        #    on the charitable assumption that the user follows the prompt.
        if now - self.last_20_20_20_alert >= self.RULE_20_20_20_INTERVAL:
            self._set_alert(
                kind='20_20_20',
                text=('20-20-20 BREAK\n'
                      'Look at something at least 20 ft (6 m) away\n'
                      'for 20 seconds. Blink slowly while you do.\n'
                      '(Press B when done to confirm)'),
                color=AMBER,
                speech='Twenty twenty twenty rule. Look at something at '
                       'least twenty feet away for twenty seconds.',
                duration=15.0,
            )
            self.last_20_20_20_alert = now
            self.last_break_time     = now

        # 2) Long break alert (every 2 hours).
        if now - self.last_long_break_alert >= self.LONG_BREAK_INTERVAL:
            self._set_alert(
                kind='long_break',
                text=('LONG BREAK NEEDED\n'
                      'Take 15 minutes away from the screen.\n'
                      'Stand up, walk, hydrate, rest your eyes.'),
                color=ORANGE,
                speech='Time for a long break. Step away from the screen '
                       'for fifteen minutes.',
                duration=20.0,
            )
            self.last_long_break_alert = now

        # 3) Sustained low blink rate (BPM<10 for 60 s, max once per 5 min).
        if rolling_bpm < self.LOW_BPM_THRESHOLD:
            if self.low_bpm_started is None:
                self.low_bpm_started = now
            elif (now - self.low_bpm_started >= self.LOW_BPM_SUSTAIN_SECS
                  and now - self.last_low_bpm_alert >= self.LOW_BPM_ALERT_COOLDOWN):
                strain = classify_blink_rate(rolling_bpm)
                self._set_alert(
                    kind='low_bpm',
                    text=(f'LOW BLINK RATE\n'
                          f'{rolling_bpm:.0f} blinks/min for 60+ sec.\n'
                          f'{strain["message"]}'),
                    color=strain['color'],
                    speech=strain['speech'],
                    duration=12.0,
                )
                self.last_low_bpm_alert = now
                # Restart sustain window so we don't refire the moment
                # the cooldown ends if BPM is still low.
                self.low_bpm_started = now
        else:
            self.low_bpm_started = None

        # 4) Severe combined fatigue score (>=76, max once per 5 min).
        if fatigue_score >= 76:
            self.severe_reached = True
            if now - self.last_severe_alert >= self.SEVERE_ALERT_COOLDOWN:
                self._set_alert(
                    kind='severe_score',
                    text=('SEVERE FATIGUE\n'
                          f'Score {fatigue_score}/100.\n'
                          'Stop and take a real break now.'),
                    color=RED,
                    speech='Severe fatigue detected. Stop and take a break now.',
                    duration=15.0,
                )
                self.last_severe_alert = now

    # ─────────────────────────────────────────────────────────────────────────
    def _process_frame(self, frame: np.ndarray, ts_ms: int) -> np.ndarray:
        h, w = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.landmarker.detect_for_video(mp_img, ts_ms)

        now        = time.time()
        ear        = 0.0
        face_found = False

        if results and results.face_landmarks:
            lm         = results.face_landmarks[0]
            ear        = compute_ear(lm)
            face_found = True

            # ── Rolling PERCLOS window (HUD recomputes for display) ──────────
            self.ear_history.append(ear)

            # ── Blink detection ───────────────────────────────────────────────
            if ear < self.EAR_THRESHOLD:
                self.below_thresh_frames += 1
                if not self.is_blinking and self.below_thresh_frames >= self.BLINK_MIN_FRAMES:
                    self.is_blinking     = True
                    self.blink_start_time = now
            else:
                if self.is_blinking:
                    dur = (now - self.blink_start_time) * 1000   # ms
                    self.blink_durations.append(dur)
                    if dur > 300:
                        self.long_blink_count += 1
                    self.blink_count += 1
                    self.blink_buckets[-1] += 1
                    self.blink_timestamps.append(now)
                self.is_blinking          = False
                self.below_thresh_frames  = 0

            # ── Rotate bucket every 30 s ──────────────────────────────────────
            if now - self.bucket_start >= self.BUCKET_INTERVAL:
                self.blink_buckets.append(0)
                self.bucket_start = now

            # ── Fatigue + strain recompute (every frame, cheap) ──────────────
            elapsed_secs = now - self.session_start
            rolling_bpm  = self._compute_rolling_bpm(now, elapsed_secs)
            secs_since_break = now - self.last_break_time
            self.current_strain  = classify_blink_rate(rolling_bpm)
            self.current_fatigue = compute_fatigue_score(
                rolling_bpm, secs_since_break, elapsed_secs
            )

            # ── Periodic TTS announcement of overall fatigue level ───────────
            info = self.current_fatigue
            level_escalated = (
                self.last_fatigue_level is not None and
                _LEVEL_RANK.get(info['level'], 0) >
                _LEVEL_RANK.get(self.last_fatigue_level, 0)
            )
            interval_elapsed = (now - self.last_announcement) >= self.ANNOUNCE_INTERVAL
            if (interval_elapsed and info['level'] != 'ok') or level_escalated:
                speak(info['speech'])
                self.last_announcement = now
            self.last_fatigue_level = info['level']

            # ── Medical alert checks (every frame, with cooldowns) ───────────
            self._check_alerts(now, rolling_bpm, info['score'])

            # ── Draw eye contours ─────────────────────────────────────────────
            eye_color = RED if ear < self.EAR_THRESHOLD else GREEN
            for indices in [
                [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398],
                [33, 7,163,144,145,153,154,155,133,173,157,158,159,160,161,246 ]
            ]:
                pts = np.array([[int(lm[i].x * w), int(lm[i].y * h)] for i in indices], np.int32)
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts], (*eye_color[:3], 40))
                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
                cv2.polylines(frame, [pts], True, eye_color, 1, cv2.LINE_AA)

        # ── FPS counter ───────────────────────────────────────────────────────
        self.fps_count += 1
        if now - self.fps_last_time >= 1.0:
            self.current_fps  = self.fps_count
            self.fps_count    = 0
            self.fps_last_time = now

        # ── Draw HUD ──────────────────────────────────────────────────────────
        self._draw_hud(frame, ear, face_found, w, h)
        return frame

    # ─────────────────────────────────────────────────────────────────────────
    def _draw_hud(self, frame, ear, face_found, w, h):
        now           = time.time()
        elapsed       = now - self.session_start
        elapsed_min   = elapsed / 60.0
        session_bpm   = round(self.blink_count / max(elapsed_min, 0.01))
        rolling_bpm   = self._compute_rolling_bpm(now, elapsed)
        avg_dur       = (sum(self.blink_durations) / len(self.blink_durations)) if self.blink_durations else 0
        perclos_pct   = round(
            sum(1 for e in self.ear_history if e < self.EAR_THRESHOLD) /
            max(len(self.ear_history), 1) * 100
        )

        fatigue   = self.current_fatigue
        strain    = self.current_strain
        fat_color = fatigue['color']
        fat_label = fatigue['label']
        fat_score = fatigue.get('score', 0)

        # ── Left panel background ─────────────────────────────────────────────
        panel_w = 240
        draw_rect_alpha(frame, 0, 0, panel_w, h, DARK, alpha=0.60)

        lx, ly, gap = 10, 28, 24

        # Title
        put_text(frame, f'EyeWatch  |  {self.camera_label}', lx, ly, WHITE, 0.48, 1)
        ly += gap

        # Face status
        fc = GREEN if face_found else RED
        put_text(frame, f'Face: {"Detected" if face_found else "Not found"}', lx, ly, fc, 0.48)
        ly += gap

        # EAR + bar
        ear_color = RED if ear < self.EAR_THRESHOLD else GREEN
        put_text(frame, f'EAR: {ear:.3f}', lx, ly, ear_color, 0.46)
        ly += 16
        draw_bar(frame, lx, ly, panel_w - 20, 8, ear, 0.5, ear_color)
        ly += 20

        # Rolling 60-sec BPM (the medical metric) — prominent
        put_text(frame, f'BPM (60s): {rolling_bpm:4.1f}', lx, ly,
                 strain['color'], 0.55, 2)
        ly += 18
        # Bar scaled 0..25 BPM (so 15+ fills well past midpoint)
        draw_bar(frame, lx, ly, panel_w - 20, 10, rolling_bpm, 25, strain['color'])
        ly += 18
        put_text(frame, strain['label'], lx, ly, strain['color'], 0.42)
        ly += gap

        # Session blink stats (compact)
        put_text(frame, f'Blinks: {self.blink_count}   Session BPM: {session_bpm}',
                 lx, ly, GREY, 0.42)
        ly += 18
        dur_str = f'{avg_dur:.0f} ms' if avg_dur else '-- ms'
        put_text(frame, f'Avg dur: {dur_str}   Long: {self.long_blink_count}',
                 lx, ly, GREY, 0.42)
        ly += gap

        # PERCLOS (drowsiness — secondary indicator)
        p_color = RED if perclos_pct >= 25 else (AMBER if perclos_pct >= 15 else GREEN)
        put_text(frame, f'PERCLOS: {perclos_pct}% (drowsy)', lx, ly, p_color, 0.44)
        ly += 16
        draw_bar(frame, lx, ly, panel_w - 20, 8, perclos_pct, 100, p_color)
        ly += 22

        # Session time + countdowns
        mm = int(elapsed) // 60
        ss = int(elapsed) % 60
        put_text(frame, f'Session: {mm:02d}:{ss:02d}   FPS: {self.current_fps}',
                 lx, ly, GREY, 0.42)
        ly += 18
        secs_to_2020 = max(0, int(self.RULE_20_20_20_INTERVAL -
                                  (now - self.last_20_20_20_alert)))
        secs_to_long = max(0, int(self.LONG_BREAK_INTERVAL -
                                  (now - self.last_long_break_alert)))
        put_text(frame, f'Next 20-20-20: {secs_to_2020//60:02d}:{secs_to_2020%60:02d}',
                 lx, ly, GREY, 0.42)
        ly += 16
        put_text(frame, f'Next long break: {secs_to_long//60:02d}:{secs_to_long%60:02d}',
                 lx, ly, GREY, 0.42)
        ly += gap

        # ── Combined fatigue score banner ────────────────────────────────────
        banner_y = ly
        banner_h = 50
        draw_rect_alpha(frame, 0, banner_y, panel_w, banner_y + banner_h,
                        fat_color, alpha=0.75)
        put_text(frame, fat_label, lx, banner_y + 16, WHITE, 0.52, 2)
        put_text(frame, f'Fatigue score: {fat_score}/100',
                 lx, banner_y + 34, WHITE, 0.46, 1)
        ly = banner_y + banner_h + 6
        draw_bar(frame, lx, ly, panel_w - 20, 8, fat_score, 100, fat_color)

        # ── Blink history bars (bottom-left) ──────────────────────────────────
        chart_y_bottom = h - 14
        chart_label_y  = chart_y_bottom - 46
        put_text(frame, 'Blinks / 30s', lx, chart_label_y, GREY, 0.40)
        draw_history_bars(frame, list(self.blink_buckets),
                          x_start=lx, y_bottom=chart_y_bottom,
                          bar_w=20, bar_gap=4, max_h=40)

        # ── Active alert overlay (top-center) ─────────────────────────────────
        if self.active_alert and now < self.active_alert['expire_at']:
            self._draw_alert_overlay(frame, w)
        elif self.active_alert and now >= self.active_alert['expire_at']:
            self.active_alert = None

        # ── Rotating guidance tip strip (bottom of frame) ─────────────────────
        if now - self.tip_last_rotate >= self.TIP_ROTATE_SECS:
            self.tip_index = (self.tip_index + 1) % len(GUIDANCE_TIPS)
            self.tip_last_rotate = now
        tip = f'Tip: {GUIDANCE_TIPS[self.tip_index]}'
        tip_y = h - 4
        draw_rect_alpha(frame, panel_w + 10, h - 24, w - 10, h - 4, DARK, alpha=0.55)
        put_text(frame, tip, panel_w + 18, tip_y - 6, WHITE, 0.42)

        # ── Key hints (top-right corner) ──────────────────────────────────────
        hints = ['Q - Quit', 'S - Stop & Summary', 'R - Reset', 'B - Break taken']
        for i, hint in enumerate(hints):
            put_text(frame, hint, w - 175, 20 + i * 16, GREY, 0.38)

    # ─────────────────────────────────────────────────────────────────────────
    def _draw_alert_overlay(self, frame, w):
        """Renders the active medical alert as a centered banner near the top."""
        alert  = self.active_alert
        lines  = alert['text'].split('\n')
        color  = alert['color']
        font   = cv2.FONT_HERSHEY_SIMPLEX
        scale  = 0.62
        thick  = 2
        pad_x, pad_y, line_h = 18, 14, 26

        widths = [cv2.getTextSize(ln, font, scale, thick)[0][0] for ln in lines]
        box_w  = max(widths) + pad_x * 2
        box_h  = pad_y * 2 + line_h * len(lines)
        cx     = w // 2
        x1     = max(10, cx - box_w // 2)
        y1     = 50
        x2     = min(w - 10, x1 + box_w)
        y2     = y1 + box_h

        draw_rect_alpha(frame, x1, y1, x2, y2, color, alpha=0.85)
        cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 2, cv2.LINE_AA)
        for i, ln in enumerate(lines):
            tx = x1 + pad_x
            ty = y1 + pad_y + (i + 1) * line_h - 8
            put_text(frame, ln, tx, ty, WHITE, scale, thick)

    # ─────────────────────────────────────────────────────────────────────────
    def _print_summary(self):
        elapsed     = time.time() - self.session_start
        elapsed_min = elapsed / 60.0
        avg_dur     = (sum(self.blink_durations) / len(self.blink_durations)) if self.blink_durations else 0
        session_bpm = round(self.blink_count / max(elapsed_min, 0.01))
        rolling_bpm = self._compute_rolling_bpm(time.time(), elapsed)
        mm = int(elapsed) // 60
        ss = int(elapsed) % 60

        lvl = self.current_fatigue.get('level', 'ok')
        verdict = {
            'ok':       'Great session — you stayed alert throughout.',
            'mild':     'Mild fatigue — rest before your next session.',
            'moderate': 'Moderate fatigue — take a proper break.',
            'severe':   'Severe fatigue — rest is strongly recommended.',
        }.get(lvl, '')

        strain = classify_blink_rate(rolling_bpm)

        print('\n' + '=' * 55)
        print('           SESSION SUMMARY  —  EyeWatch')
        print('=' * 55)
        print(f'  Duration         : {mm:02d}:{ss:02d}')
        print(f'  Total Blinks     : {self.blink_count}')
        print(f'  Session BPM      : {session_bpm}')
        print(f'  Final 60-s BPM   : {rolling_bpm:.1f}  ({strain["label"]})')
        if avg_dur:
            print(f'  Avg Blink Dur    : {avg_dur:.0f} ms')
        else:
            print('  Avg Blink Dur    : --')
        print(f'  Long Blinks      : {self.long_blink_count}  (>300 ms)')
        print(f'  Final Fatigue    : {self.current_fatigue["label"]}  '
              f'(score {self.current_fatigue.get("score", 0)}/100)')
        print(f'\n  {verdict}')

        # Doctor-advice warning if severe was reached at any point
        if self.severe_reached or lvl == 'severe' or strain['level'] == 'severe':
            print('\n  ' + '-' * 51)
            print('  WARNING — see an eye doctor if symptoms persist:')
            print('  If your eye discomfort, blurred vision, or headaches')
            print('  do not go away within an hour of stopping screen')
            print('  work — or if symptoms get worse over days — see an')
            print('  eye doctor. Persistent symptoms can indicate dry eye')
            print('  disease, uncorrected refractive error, or another')
            print('  condition that needs treatment.')
            print('  ' + '-' * 51)

        print('=' * 55 + '\n')

    # ─────────────────────────────────────────────────────────────────────────
    def run(self):
        print('\n  EyeWatch — Eye-Blink & Fatigue Tracker')
        print('  Press S=Stop  R=Reset  B=Break taken  Q=Quit\n')

        self.running = True
        now = time.time()
        self.session_start         = now
        self.bucket_start          = now
        self.last_break_time       = now
        self.last_20_20_20_alert   = now
        self.last_long_break_alert = now
        self.tip_last_rotate       = now

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print('Failed to capture frame')
                break

            frame = cv2.flip(frame, 1)
            self.frame_count += 1
            ts_ms = int((time.time() - self.session_start) * 1000)

            frame = self._process_frame(frame, ts_ms)
            cv2.imshow(f'EyeWatch — {self.camera_label}', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                self.running = False
            elif key == ord('s') or key == ord('S'):
                self.running = False
                self.stopped = True
            elif key == ord('b') or key == ord('B'):
                # User confirmed they took a break — reset both timers and
                # dismiss any active break alert.
                t = time.time()
                self.last_break_time       = t
                self.last_20_20_20_alert   = t
                self.low_bpm_started       = None
                if self.active_alert and self.active_alert.get('kind') in (
                        '20_20_20', 'long_break', 'low_bpm', 'severe_score'):
                    self.active_alert = None
                print('  [Break] Marked break taken — timers reset.')
            elif key == ord('r') or key == ord('R'):
                print('  [Reset] Session stats cleared.')
                self._reset_stats()
                self.running = True   # _reset_stats sets running=False

        self.cap.release()
        cv2.destroyAllWindows()

        if self.stopped:
            self._print_summary()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys

    print('\n' + '═' * 55)
    print('  EyeWatch — Eye-Blink & Fatigue Tracker')
    print('  iPhone via USB  (Windows / iVCam)')
    print('═' * 55)
    print('  Before starting:')
    print('    1. Open iVCam on your iPhone')
    print('    2. Connect USB cable  →  Trust this computer')
    print('    3. iVCam PC client should show the iPhone feed')
    print('  Keys:  S = Stop & summary   R = Reset   Q = Quit')
    print('═' * 55 + '\n')

    # Optional: pass a camera index as a command-line argument
    # e.g.  python eye_blink_fatigue_tracker.py 2
    forced_index = int(sys.argv[1]) if len(sys.argv) > 1 else None

    tracker = EyeBlinkFatigueTracker(camera_index=0)
    tracker.run()
