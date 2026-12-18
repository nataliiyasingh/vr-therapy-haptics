import argparse
import asyncio
import csv
import html
import http.server
import json
import math
import os
import random
import socket
import sys
import threading
import time
import webbrowser
from collections import deque

import numpy as np

VIDEO_DEFAULT = "exposure_video.avi"

LEVEL_T = [2.0, 10.0, 15.0, 21.0, 30.0]
LEVEL_EXPOSURE = [0.0, 0.25, 0.50, 0.75, 1.0]
LEVEL_NAMES = ["Elevator closed", "Doors parting", "Floor opening", "Floor mostly open", "Fully exposed"]

CAL_S = 6                       # baseline measurement time (seconds)
CAL_S_HW = 30                   # baseline time with real sensors

LOW_T, HIGH_T = 25, 45          # target zone for the arousal score (0-100)
STEP_UP_S = 4.0                 # minimum seconds before the controller raises exposure
STEP_DOWN_S = 2.5               # minimum seconds before it lowers exposure (reacts faster when arousal is high)
STABLE_TARGET_ADVANCE_S = 6.0   # seconds inside the target zone before moving up a level
GOAL_HOLD_S = 8.0               # seconds the top level must be held in the zone to count as goal reached

ELEV, WARN, CRIT = 0.20, 0.35, 0.55   # heart-rate rise over resting: elevated / warning / critical
CRIT_HOLD = 2.0                       # seconds at critical before an automatic safety reset
HARD_MAX = 140                        # absolute heart-rate limit (bpm)

REC_MIN_S, CALM_PCT, CALM_HOLD = 12, 0.10, 5   # recovery: minimum time, "calm" HR rise, hold time

PWM_MIN, PWM_MAX = 80, 255
FWD_SPEED, BACK_SPEED = 3.0, 5.0      # video seconds per second going forward / rewinding
IDLE_SWAY = 0.35

PROFILES = {
    "calm":     {"sens": 0.80, "habit": 0.50, "floor": 0.40},
    "moderate": {"sens": 1.00, "habit": 0.50, "floor": 0.30},
    "anxious":  {"sens": 1.30, "habit": 0.40, "floor": 0.45},
}
DEFAULT_BATCH = ["calm", "anxious"]

HR_SPAN, GSR_SPAN_US = 0.75, 10.0           # how big a rise counts as "full" arousal (simulated patient)
HW_HR_SPAN, HW_GSR_SPAN_US = 0.40, 3.0      # same, for real sensors
W_HR, W_GSR = 0.6, 0.4                      # weights of heart rate and skin conductance in the score

SERIAL_PORT, SERIAL_BAUD = "COM3", 115200
SENSOR_TIMEOUT_S = 3.0          # no fresh sensor data for this long = link lost

PHONE_HTTP_PORT = 8000
PHONE_WS_PORT = 8765
PHONE_PAGE = "haptic_wristband.html"

OUT_DIR_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "session_reports")

PHASE_NAMES = {"CAL": "Calibration", "EXPO": "Exposure", "RESET": "Safety reset", "RECOV": "Recovery"}


def mmss(t):
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


class SerialSensors:
    def __init__(self, port, baud=SERIAL_BAUD):
        import serial
        self.ser = serial.Serial(port, baud, timeout=1)
        time.sleep(2)                                   # the ESP32 restarts when the port opens
        self.ser.reset_input_buffer()
        self.lock = threading.Lock()
        self.latest = None
        self.last_hr = None
        self.last_t = 0.0
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            try:
                line = self.ser.readline().decode("ascii", "ignore").strip()
                if not line.startswith("D,"):
                    continue                            # boot messages and '#' debug lines
                vals = [float(x) for x in line.split(",")[1:5]]
                if len(vals) != 4:
                    continue
                hr, gsr, hrv, resp = vals
                if hr > 0:
                    self.last_hr = hr
                elif self.last_hr is None:
                    continue                            # no heartbeat detected yet: keep waiting
                else:
                    hr = self.last_hr                   # finger briefly off: hold the last heart rate
                with self.lock:
                    self.latest = (hr, gsr, hrv, resp)
                    self.last_t = time.time()
            except Exception:
                time.sleep(0.1)

    def read(self):
        with self.lock:
            if self.latest is None or time.time() - self.last_t > SENSOR_TIMEOUT_S:
                return None
            return self.latest

    def close(self):
        self.running = False
        try:
            self.ser.close()
        except Exception:
            pass


class PhoneHaptics:

    def __init__(self, http_port=PHONE_HTTP_PORT, ws_port=PHONE_WS_PORT):
        self.http_port, self.ws_port = http_port, ws_port
        self.loop = None
        self.clients = set()
        self.current = {"mode": "off"}
        self.last_sent = None
        self.ok = False
        self.httpd = None
        self.ready = threading.Event()

    @staticmethod
    def local_ip():
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
                sk.connect(("10.255.255.255", 1))
                return sk.getsockname()[0]
        except OSError:
            return "127.0.0.1"

    def start(self):
        try:
            import websockets  # noqa: F401
        except ImportError:
            print("Phone haptics disabled. Install with: pip install websockets")
            return
        folder = os.path.dirname(os.path.abspath(__file__))
        if not os.path.exists(os.path.join(folder, PHONE_PAGE)):
            print(f"Phone haptics disabled: {PHONE_PAGE} must be beside this script")
            return

        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=folder, **kw)

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self.path = "/" + PHONE_PAGE
                return super().do_GET()

            def log_message(self, *a):
                pass

        try:
            self.httpd = http.server.ThreadingHTTPServer(("0.0.0.0", self.http_port), Handler)
        except OSError as e:
            print(f"Phone haptics disabled: HTTP port {self.http_port} unavailable: {e}")
            return
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        threading.Thread(target=self._ws_thread, daemon=True).start()
        self.ready.wait(3)
        if self.ok:
            print(f"On the Android phone (same Wi-Fi) open: http://{self.local_ip()}:{self.http_port}")
            print("Then tap Connect on the phone page.")
        else:
            print("Phone WebSocket server did not start.")

    def _ws_thread(self):
        import websockets

        async def handler(ws):
            self.clients.add(ws)
            try:
                await ws.send(json.dumps(self.current))
                async for _ in ws:
                    pass
            except Exception:
                pass
            finally:
                self.clients.discard(ws)

        async def main():
            self.loop = asyncio.get_running_loop()
            async with websockets.serve(handler, "0.0.0.0", self.ws_port):
                self.ok = True
                self.ready.set()
                await asyncio.Future()

        try:
            asyncio.run(main())
        except Exception as e:
            print("Phone WebSocket stopped:", e)
        self.ready.set()

    def send(self, msg):
        self.current = msg
        if not (self.ok and self.loop):
            return
        payload = json.dumps(msg)

        async def push():
            for client in list(self.clients):
                try:
                    await client.send(payload)
                except Exception:
                    self.clients.discard(client)

        asyncio.run_coroutine_threadsafe(push(), self.loop)

    @staticmethod
    def message_for(s):
        if s.state == "EXPO":
            return {"mode": "exposure", "level": s.level + 1}
        if s.state == "RECOV":
            return {"mode": "recovery"}
        return {"mode": "off"}

    def update(self, s):
        msg = self.message_for(s)
        if msg != self.last_sent:
            self.last_sent = msg
            self.send(msg)

    def stop(self):
        self.send({"mode": "off"})
        time.sleep(0.15)
        if self.httpd:
            self.httpd.shutdown()


# ============================================================
# SIMULATED PATIENT
# ============================================================

class Patient:
    """Synthetic heart rate / skin conductance that react to the exposure, with lag, noise and habituation."""

    def __init__(self, rng, profile="moderate"):
        p = PROFILES[profile]
        self.rng = rng
        self.arousal = 0.0
        self.sens = p["sens"]
        self.habit = p["habit"]
        self.floor = p["floor"]
        self.scr = 0.0
        self.fear_t = 0.0
        self.fear_amt = 0.0

    def scare(self, seconds=8, amount=30):
        self.fear_t, self.fear_amt = seconds, amount

    def clear(self):
        self.fear_t = 0.0

    def step(self, exposure, presence, dt):
        if exposure > 0.2:                      # habituation: repeated exposure scares less
            self.sens = max(self.floor, self.sens - self.habit * dt / 60.0)
        target = min(100.0, 100.0 * exposure * self.sens * presence)
        if self.fear_t > 0:
            target = min(100.0, target + self.fear_amt)
            self.fear_t = max(0.0, self.fear_t - dt)
        tau = 2.5 if target > self.arousal else 3.5          # reacts fast, calms a little slower
        self.arousal += (target - self.arousal) * min(1.0, dt / tau)
        self.scr *= math.exp(-dt / 2.5)
        if self.rng.random() < (0.025 + 0.10 * self.arousal / 100.0) * dt:
            self.scr += self.rng.uniform(0.3, 0.8)
        g = self.rng.gauss
        hr = 72 + 0.48 * self.arousal + g(0, 1.0)
        gsr = 2 + 0.09 * self.arousal + self.scr + g(0, 0.04)
        hrv = max(10.0, 55 - 0.34 * self.arousal + g(0, 1.8))
        resp = 14 + 0.10 * self.arousal + g(0, 0.35)
        return hr, gsr, hrv, resp

class Session:
    """Phases: CAL (baseline) -> EXPO (exposure) <-> RESET (safety fade) -> RECOV (recovery) -> EXPO."""

    def __init__(self, adaptive=True, seed=1, video_len=61.6, keep_log=True,
                 cal_s=CAL_S, hr_span=HR_SPAN, gsr_span=GSR_SPAN_US,
                 source="Simulated patient", profile="moderate"):
        self.rng = random.Random(seed)
        self.profile = profile
        self.patient = Patient(self.rng, profile)
        self.adaptive = adaptive
        self.vlen = video_len
        self.keep_log = keep_log
        self.sensor_hook = None               # set to a function that returns real readings (or None)
        self.link_wait = 0.0                  # seconds without usable sensor data
        self.cal_s, self.hr_span, self.gsr_span = cal_s, hr_span, gsr_span
        self.source = source
        self.started_at = time.time()

        self.state = "CAL"
        self.t = 0.0
        self.level = 0                        # 0-4 internally, shown as 1-5
        self.pos = LEVEL_T[0]

        self.HR, self.GSR, self.HRV, self.RESP = 72.0, 2.0, 55.0, 14.0
        self._init = False
        self.hb = self.gb = 0.0               # resting (baseline) heart rate / skin conductance
        self.rise = 0.0
        self.idx = 0.0                        # arousal score 0-100
        self.alert = 0
        self.exposure = 0.0
        self.haptic = 0.0
        self.pwm = 0
        self.fade = 0.0

        self.cal_t = self.cal_hr = self.cal_gsr = 0.0
        self.cal_n = 0
        self.crit_t = self.calm_t = self.rec_t = self.rt = 0.0
        self.last_step = -99.0
        self.ready = False
        self._tele = False
        self.stable_t = 0.0
        self.goal_t = None
        self._sample_t = 0.0
        self._alert_log_t = -99.0

        self.resets = 0
        self.ups = self.downs = 0
        self.mode_switches = 0
        self.max_hr = 0.0
        self.max_idx = 0.0
        self.hr_sum = 0.0
        self.hr_n = 0
        self.t_expo = self.t_engaged = self.t_target = 0.0
        self.max_level = 0
        self.max_level_t = None
        self.last_rec = 0.0
        self.suds_log = []
        self.ctrl_msg = "Measuring resting heart rate"

        self.idx_hist = deque(maxlen=240)     # last 2 minutes of the arousal score (for the live graph)
        self.events = []                      # (time_s, text, kind)
        self.samples = []                     # one row every 0.5 s, used for the report charts
        self.log("Baseline measurement started: sit still.")

    def log(self, msg, kind="info"):
        self.events.append((self.t, msg, kind))

    @property
    def video_time(self):
        sway = IDLE_SWAY * math.sin(self.t * 1.3) if self.state != "RESET" else 0.0
        return float(np.clip(self.pos + sway, 0.0, self.vlen - 0.05))

    @property
    def avg_hr(self):
        return self.hr_sum / self.hr_n if self.hr_n else 0.0

    @property
    def pct_target(self):
        return 100.0 * self.t_target / self.t_engaged if self.t_engaged > 0.1 else 0.0

    @property
    def zone(self):
        return "in" if LOW_T <= self.idx <= HIGH_T else ("high" if self.idx > HIGH_T else "low")

    def _enter_expo(self, resumed=False):
        self.state = "EXPO"
        self.crit_t = 0.0
        self.last_step = self.t
        self.stable_t = 0.0
        if not self.adaptive:
            self.level = len(LEVEL_T) - 1
        elif resumed:
            self.level = min(self.level, 1)
        else:
            self.level = 0
        self.ctrl_msg = "Exposure running"

    def _start_reset(self, reason):
        self.state = "RESET"
        self.rt = 0.0
        self._tele = False
        self.resets += 1
        self.patient.clear()
        self.log(f"SAFETY RESET: {reason}. Screen fades, video returns to the start, recovery begins.", "safety")

    # ------------------------------ user actions ------------------------------
    def scare(self):
        if self.state == "EXPO":
            self.patient.scare(8, 30)
            self.log("Simulated mild scare (arousal pushed up for a few seconds).", "user")

    def panic(self):
        if self.state == "EXPO":
            self.patient.scare(10, 70)
            self.log("Simulated strong scare (arousal pushed up sharply).", "user")

    def reset_now(self):
        if self.state == "EXPO":
            self._start_reset("operator pressed the reset key")

    def toggle_mode(self):
        self.adaptive = not self.adaptive
        self.mode_switches += 1
        if self.state == "EXPO":
            self.level = min(self.level, 1) if self.adaptive else len(LEVEL_T) - 1
            self.last_step = self.t
            self.stable_t = 0.0
        self.log("Mode switched to " + ("Adaptive." if self.adaptive else "Fixed (full exposure, no adaptation)."), "user")

    def resume(self):
        if self.state == "RECOV" and self.ready:
            self._enter_expo(resumed=True)
            self.log(f"Exposure resumed at Level {self.level + 1}.", "recovery")

    def suds(self, value):
        self.suds_log.append((self.t, value))
        self.log(f"Self-reported distress (SUDS): {value} out of 100 (arousal score was {self.idx:.0f}).", "user")

    def step(self, dt):
        self.t += dt
        self.exposure = float(np.interp(self.pos, LEVEL_T, LEVEL_EXPOSURE)) if self.state == "EXPO" else 0.0

        if self.sensor_hook:
            hw = self.sensor_hook()
            if hw is None:
                # Real-sensor mode with no usable data: never fall back to simulated numbers silently.
                self.link_wait += dt
                self.ctrl_msg = "Waiting for sensor data"
                if self.state == "EXPO" and self.link_wait >= SENSOR_TIMEOUT_S:
                    self._start_reset(f"no data from the sensors for {SENSOR_TIMEOUT_S:.0f} s")
                if self.state == "RESET":
                    self._run_reset(dt)
                self._haptics()
                return
            self.link_wait = 0.0
            hr_r, gsr_r, hrv_r, resp_r = hw
        else:
            hr_r, gsr_r, hrv_r, resp_r = self.patient.step(self.exposure, 0.85 + 0.15 * self.haptic, dt)

        if not self._init:
            self.HR, self.GSR, self.HRV, self.RESP = hr_r, gsr_r, hrv_r, resp_r
            self._init = True
        else:
            a = 1.0 - math.exp(-dt / 1.0)                  # smoothing
            self.HR += a * (hr_r - self.HR)
            self.GSR += a * (gsr_r - self.GSR)
            self.HRV += a * (hrv_r - self.HRV)
            self.RESP += a * (resp_r - self.RESP)

        self._alert_and_index()

        if self.state == "CAL":
            self.ctrl_msg = "Measuring resting heart rate"
            self.cal_t += dt
            self.cal_hr += hr_r
            self.cal_gsr += gsr_r
            self.cal_n += 1
            if self.cal_t >= self.cal_s:
                self.hb = self.cal_hr / max(1, self.cal_n)
                self.gb = self.cal_gsr / max(1, self.cal_n)
                self._enter_expo()
                self.log(f"Baseline measured: resting heart rate {self.hb:.0f} bpm. "
                         f"Exposure starts at Level {self.level + 1}.")
        elif self.state == "EXPO":
            self._run_expo(dt)
        elif self.state == "RESET":
            self._run_reset(dt)
        elif self.state == "RECOV":
            self._run_recovery(dt)

        self._haptics()
        self._record(dt)

    def _alert_and_index(self):
        if self.hb <= 0:
            return
        self.rise = (self.HR - self.hb) / self.hb
        hr_score = (self.HR - self.hb) / max(1.0, self.hr_span * self.hb)
        gsr_score = (self.GSR - self.gb) / max(0.1, self.gsr_span)
        self.idx = 100.0 * float(np.clip(W_HR * hr_score + W_GSR * gsr_score, 0, 1))
        lvl = 3 if self.rise >= CRIT else 2 if self.rise >= WARN else 1 if self.rise >= ELEV else 0
        if lvl > self.alert and lvl >= 2 and self.t - self._alert_log_t > 8.0:
            self._alert_log_t = self.t
            self.log(f"Heart rate is {self.rise * 100:.0f}% above resting ({self.HR:.0f} bpm): "
                     + ("warning level." if lvl == 2 else "critical level."), "info" if lvl == 2 else "safety")
        self.alert = lvl

    def _run_expo(self, dt):
        self.t_expo += dt
        self.max_hr = max(self.max_hr, self.HR)
        self.max_idx = max(self.max_idx, self.idx)
        self.hr_sum += self.HR
        self.hr_n += 1
        if self.level > self.max_level:
            self.max_level, self.max_level_t = self.level, self.t
        if self.exposure > 0.15:
            self.t_engaged += dt
            if LOW_T <= self.idx <= HIGH_T:
                self.t_target += dt

        # ---------------- safety monitor ----------------
        self.crit_t = self.crit_t + dt if self.rise >= CRIT else max(0.0, self.crit_t - dt)
        if self.HR >= HARD_MAX:
            self._start_reset(f"heart rate above the {HARD_MAX} bpm limit")
            return
        if self.crit_t >= CRIT_HOLD:
            self._start_reset(f"heart rate more than {CRIT * 100:.0f}% above resting for {CRIT_HOLD:.0f} s")
            return
        self.stable_t = self.stable_t + dt if self.zone == "in" else 0.0
        if self.adaptive:
            since = self.t - self.last_step
            top = len(LEVEL_T) - 1
            if self.zone == "high" and self.level > 0 and since >= STEP_DOWN_S:
                self.level -= 1
                self.downs += 1
                self.last_step, self.stable_t = self.t, 0.0
                self.ctrl_msg = "Arousal above zone: easing exposure"
                self.log(f"Arousal score {self.idx:.0f} was above the target zone: "
                         f"exposure lowered to Level {self.level + 1}.", "down")
            elif self.zone == "low" and self.level < top and since >= STEP_UP_S:
                self.level += 1
                self.ups += 1
                self.last_step, self.stable_t = self.t, 0.0
                self.ctrl_msg = "Arousal below zone: raising exposure"
                self.log(f"Arousal score {self.idx:.0f} was below the target zone: "
                         f"exposure raised to Level {self.level + 1}.", "up")
            elif (self.zone == "in" and self.level < top and since >= STEP_UP_S
                  and self.stable_t >= STABLE_TARGET_ADVANCE_S):
                self.level += 1
                self.ups += 1
                self.last_step, self.stable_t = self.t, 0.0
                self.ctrl_msg = "Arousal steady in zone: moving up"
                self.log(f"Arousal stayed inside the target zone: exposure advanced to Level {self.level + 1}.", "up")
            elif self.level == top and self.zone == "in" and self.stable_t >= GOAL_HOLD_S:
                if not self.goal_t:
                    self.goal_t = self.t
                    self.log("Goal reached: the top level was held inside the target zone. "
                             "Press Q to end the session and open the report.", "up")
                self.ctrl_msg = "Goal reached: top level held. Press Q to finish"
            elif self.zone == "in":
                self.ctrl_msg = "In target zone: holding this level"
            elif self.zone == "high":
                self.ctrl_msg = "Arousal above zone: waiting to ease off" if self.level > 0 \
                    else "Arousal above zone at lowest level: holding"
            else:
                self.ctrl_msg = "Arousal below zone: waiting to raise" if self.level < top \
                    else "Arousal below zone at top level: holding"
        else:
            self.ctrl_msg = "Fixed mode: no adaptation"
        target = LEVEL_T[self.level]
        speed = (FWD_SPEED if target > self.pos else BACK_SPEED) * dt
        if abs(target - self.pos) <= speed:
            self.pos = target
        else:
            self.pos += speed if target > self.pos else -speed

    def _run_reset(self, dt):
        self.rt += dt
        self.fade = min(self.rt, 1.0) if self.rt < 1.5 else max(0.0, 1.0 - (self.rt - 1.5))
        if self.rt >= 1.0 and not self._tele:
            self.pos, self._tele = LEVEL_T[0], True
        if self.rt >= 2.5:
            self.state, self.rec_t, self.calm_t, self.crit_t = "RECOV", 0.0, 0.0, 0.0
            self.ready, self.fade = False, 0.0
            self.ctrl_msg = "Recovery: waiting for heart rate to settle"

    def _run_recovery(self, dt):
        self.rec_t += dt
        self.calm_t = self.calm_t + dt if self.rise < CALM_PCT else 0.0
        if not self.ready and self.rec_t >= REC_MIN_S and self.calm_t >= CALM_HOLD:
            self.ready, self.last_rec = True, self.rec_t
            self.ctrl_msg = "Recovered: press SPACE to continue"
            self.log(f"Heart rate back near resting after {self.rec_t:.0f} s. Waiting for SPACE to resume.", "recovery")

    def _haptics(self):
        if self.state == "EXPO":
            h = LEVEL_EXPOSURE[self.level]
        elif self.state == "RECOV":
            h = 0.25 if (self.rec_t % 10.0) < 4.0 else 0.0     # 4 s buzz (in), 6 s quiet (out)
        else:
            h = 0.0
        self.haptic = h
        self.pwm = 0 if h < 0.05 else int(PWM_MIN + (PWM_MAX - PWM_MIN) * h)

    def _record(self, dt):
        self._sample_t += dt
        if self._sample_t >= 0.5:
            self._sample_t = 0.0
            self.idx_hist.append(self.idx)
            if self.keep_log:
                self.samples.append((self.t, self.state, self.HR, self.GSR, self.HRV, self.RESP, self.idx,
                                     self.level + 1 if self.state == "EXPO" else 1,
                                     self.exposure, self.haptic, self.pwm, self.alert))


REPORT_CSS = """
:root { --ink:#14202b; --muted:#566573; --line:#d5dcdf; --bg:#f4f6f6; --card:#ffffff; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font-family: system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; line-height:1.5; }
main { max-width: 920px; margin: 0 auto; padding: 32px 20px 56px; }
h1 { font-size: 1.9rem; margin: 0 0 4px; letter-spacing: -0.01em; }
h3 { font-size: 1rem; margin: 1.8rem 0 .5rem; }
.meta { color: var(--muted); margin: 0; }
.cards { display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-top: 20px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
.card .label { color:var(--muted); font-size:.85rem; }
.card .value { font-size:1.7rem; font-weight:650; margin:2px 0; }
.card .sub { color:var(--muted); font-size:.85rem; }
.chart { width:100%; height:auto; background:var(--card); border:1px solid var(--line); border-radius:12px; }
.chart .grid { stroke:#e6eaec; stroke-width:1; }
.chart .axis { stroke:#9aa7ad; stroke-width:1; }
.chart .tick { font-size:11px; fill:#566573; }
.chart .shade-label { font-size:11px; fill:#6b5b2e; }
.chart .band-label { font-size:11px; fill:#1d6b3a; }
.chart .line-label { font-size:11px; }
@media print { body { background:#fff; } main { padding:0; } .card, .chart { break-inside: avoid; } }
"""


def _esc(x):
    return html.escape(str(x))


def _phase_segments(samples, phases):
    segs, start, last = [], None, None
    for row in samples:
        if row[1] in phases:
            if start is None:
                start = row[0]
            last = row[0]
        elif start is not None:
            segs.append((start, row[0]))
            start = None
    if start is not None:
        segs.append((start, max(last, samples[-1][0])))
    return segs


def _svg_chart(xs, ys, x_max, y_lo, y_hi, color, y_ticks, step=False, band=None, hlines=(), shades=(),
               width=860, height=230):
    ml, mr, mt, mb = 46, 14, 10, 30
    pw, ph = width - ml - mr, height - mt - mb
    x_max = max(x_max, 1.0)
    X = lambda t: ml + pw * min(max(t / x_max, 0.0), 1.0)
    Y = lambda v: mt + ph * (1 - (min(max(v, y_lo), y_hi) - y_lo) / (y_hi - y_lo))
    o = [f'<svg class="chart" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img">']
    for a, b, fill, label in shades:
        o.append(f'<rect x="{X(a):.1f}" y="{mt}" width="{max(X(b) - X(a), 1):.1f}" height="{ph}" fill="{fill}"/>')
        if label and X(b) - X(a) > 46:
            o.append(f'<text x="{X(a) + 4:.1f}" y="{mt + 13}" class="shade-label">{_esc(label)}</text>')
    if band:
        lo, hi, fill, label = band
        o.append(f'<rect x="{ml}" y="{Y(hi):.1f}" width="{pw}" height="{Y(lo) - Y(hi):.1f}" fill="{fill}"/>')
        o.append(f'<text x="{ml + 6}" y="{Y(hi) + 13:.1f}" class="band-label">{_esc(label)}</text>')
    for v, txt in y_ticks:
        y = Y(v)
        o.append(f'<line x1="{ml}" x2="{width - mr}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        o.append(f'<text x="{ml - 6}" y="{y + 4:.1f}" text-anchor="end" class="tick">{_esc(txt)}</text>')
    tick = next((c for c in (5, 10, 15, 20, 30, 60, 120, 300, 600) if x_max / c <= 8), 600)
    t = 0.0
    while t <= x_max + 0.01:
        o.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{mt + ph}" y2="{mt + ph + 4}" class="axis"/>')
        o.append(f'<text x="{X(t):.1f}" y="{height - 8}" text-anchor="middle" class="tick">{mmss(t)}</text>')
        t += tick
    o.append(f'<line x1="{ml}" x2="{ml}" y1="{mt}" y2="{mt + ph}" class="axis"/>')
    o.append(f'<line x1="{ml}" x2="{width - mr}" y1="{mt + ph}" y2="{mt + ph}" class="axis"/>')
    for v, col, label in hlines:
        y = Y(v)
        o.append(f'<line x1="{ml}" x2="{width - mr}" y1="{y:.1f}" y2="{y:.1f}" stroke="{col}" '
                 f'stroke-dasharray="6 4" stroke-width="1.5"/>')
        o.append(f'<text x="{width - mr - 4}" y="{y - 4:.1f}" text-anchor="end" class="line-label" '
                 f'fill="{col}">{_esc(label)}</text>')
    if len(xs) > 1:
        if step:
            keep = [0] + [i for i in range(1, len(ys)) if ys[i] != ys[i - 1]] + [len(ys) - 1]
            d, first = [], True
            for i in sorted(set(keep)):
                if first:
                    d.append(f"M{X(xs[i]):.1f},{Y(ys[i]):.1f}")
                    first = False
                else:
                    d.append(f"H{X(xs[i]):.1f}V{Y(ys[i]):.1f}")
            o.append(f'<path d="{"".join(d)}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>')
        else:
            stride = max(1, len(xs) // 500)
            pts = " ".join(f"{X(xs[i]):.1f},{Y(ys[i]):.1f}" for i in range(0, len(xs), stride))
            o.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
    o.append("</svg>")
    return "".join(o)


def build_report_html(s, stamp_text):
    samples = s.samples
    end_t = max(s.t, 1.0)
    cards = [
        ("Highest level reached",
         f"Level {s.max_level + 1} of 5" if s.t_expo >= 1 else "-",
         (LEVEL_NAMES[s.max_level] + (f", reached at {mmss(s.max_level_t)}" if s.max_level_t else ""))
         if s.t_expo >= 1 else "no exposure yet"),
        ("Time in target zone", f"{s.pct_target:.0f}%"),
        ("Peak arousal score", f"{s.max_idx:.0f} / 100"),
        ("Peak heart rate", f"{s.max_hr:.0f} bpm"),
        ("Safety resets", f"{s.resets}"),
        ("Session length", mmss(s.t), f"exposure time {mmss(s.t_expo)}"),
    ]
    cards_html = "".join(
    f'<div class="card">'
    f'<div class="label">{_esc(a)}</div>'
    f'<div class="value">{_esc(b)}</div>'
    f'</div>'
    for a, b, *_ in cards
)

    charts = ""
    if len(samples) > 2:
        xs = [r[0] for r in samples]
        shades = ([(a, b, "#ececec", "Baseline") for a, b in _phase_segments(samples, ("CAL",))]
                  + [(a, b, "#fbefd5", "Safety reset / recovery") for a, b in _phase_segments(samples, ("RESET", "RECOV"))])
        lv = _svg_chart(xs, [r[7] for r in samples], end_t, 0.5, 5.5, "#2f4b9a",
                        [(i, str(i)) for i in range(1, 6)], step=True, shades=shades)
        ar = _svg_chart(xs, [r[6] for r in samples], end_t, 0, 100, "#0e7490",
                        [(v, str(v)) for v in (0, 25, 50, 75, 100)],
                        band=(LOW_T, HIGH_T, "rgba(22,163,74,0.16)", f"Target zone {LOW_T}-{HIGH_T}"), shades=shades)
        hrs = [r[2] for r in samples]
        base = s.hb if s.hb > 0 else hrs[0]
        crit_hr = base * (1 + CRIT)
        lo = int(math.floor((min(min(hrs), base) - 5) / 10.0) * 10)
        hi = int(math.ceil((max(max(hrs), crit_hr) + 5) / 10.0) * 10)
        hr = _svg_chart(xs, hrs, end_t, lo, hi, "#b42318", [(v, str(v)) for v in range(lo, hi + 1, 10)],
                        hlines=[(base, "#6b7a85", "resting baseline"),
                                (crit_hr, "#b42318", f"critical limit (+{CRIT * 100:.0f}%)")], shades=shades)
        charts = ("<h3>Exposure level (1-5)</h3>" + lv +
                  "<h3>Arousal score (0-100)</h3>" + ar +
                  "<h3>Heart rate (bpm)</h3>" + hr)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Session report {_esc(stamp_text)}</title><style>{REPORT_CSS}</style></head>
<body><main>
<h1>Session report</h1>
<p class="meta">{_esc(stamp_text)} &middot; {"Adaptive" if s.adaptive else "Fixed"} mode &middot; {_esc(s.source)}</p>
<div class="cards">{cards_html}</div>
{charts}
</main></body></html>"""


SUMMARY_HEADERS = ["Date", "Time", "Mode at end", "Data source", "Session length (min:sec)",
                   "Exposure time (min:sec)", "Highest level reached (1-5)", "Time in target zone (%)",
                   "Peak arousal score (0-100)", "Resting heart rate (bpm)", "Peak heart rate (bpm)",
                   "Safety resets", "Times exposure was raised", "Times exposure was lowered", "Report file"]

RAW_HEADERS = ["Time (s)", "Phase", "Heart rate (bpm)", "Skin conductance (uS)", "Heart rate variability (ms)",
               "Breathing rate (per min)", "Arousal score (0-100)", "Exposure level (1-5)",
               "Exposure amount (0-1)", "Phone vibration strength (0-1)", "Motor PWM (0-255)",
               "Heart rate alert (0 normal - 3 critical)"]


def save_session_outputs(s, out_dir=OUT_DIR_DEFAULT, save_raw=False, prefix="session"):
    os.makedirs(out_dir, exist_ok=True)
    started = time.localtime(s.started_at)
    stamp = time.strftime("%Y%m%d_%H%M%S", started)
    pretty = time.strftime("%d %b %Y, %H:%M", started)
    tag = s.profile if s.source.startswith("Sim") else "real"
    base0 = f"{prefix}_{stamp}_{tag}_{'adaptive' if s.adaptive else 'fixed'}"
    base, n = base0, 1
    while os.path.exists(os.path.join(out_dir, base + ".html")):
        n += 1
        base = f"{base0}_{n}"
    name = base + ".html"
    path = os.path.join(out_dir, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_report_html(s, pretty))

    csv_path = os.path.join(out_dir, "sessions_summary.csv")
    is_new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(SUMMARY_HEADERS)
        w.writerow([time.strftime("%Y-%m-%d", started), time.strftime("%H:%M", started),
                    "Adaptive" if s.adaptive else "Fixed", s.source, mmss(s.t), mmss(s.t_expo),
                    s.max_level + 1 if s.t_expo >= 1 else "", f"{s.pct_target:.0f}", f"{s.max_idx:.0f}",
                    f"{s.hb:.0f}", f"{s.max_hr:.0f}", s.resets, s.ups, s.downs, name])

    if save_raw:
        with open(os.path.join(out_dir, base + "_raw_numbers.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(RAW_HEADERS)
            for r in s.samples:
                w.writerow([f"{r[0]:.1f}", PHASE_NAMES.get(r[1], r[1]), f"{r[2]:.1f}", f"{r[3]:.2f}", f"{r[4]:.1f}",
                            f"{r[5]:.1f}", f"{r[6]:.1f}", r[7], f"{r[8]:.2f}", f"{r[9]:.2f}", r[10], r[11]])
        with open(os.path.join(out_dir, base + "_events.txt"), "w", encoding="utf-8") as f:
            for t, m, _k in s.events:
                f.write(f"[{mmss(t)}] {m}\n")
    return path

CW, CH, VW = 1120, 640, 600
BG, PANEL = (24, 29, 35), (43, 51, 60)
GREEN, ORANGE, BLUE, RED, LIGHT = (90, 190, 90), (30, 145, 245), (225, 170, 70), (60, 60, 235), (220, 190, 110)
TEXT, DIM = (235, 240, 245), (170, 182, 192)


class Dashboard:

    def __init__(self, cv2):
        self.cv2 = cv2

    def txt(self, img, s, x, y, size=0.55, col=TEXT, th=1):
        self.cv2.putText(img, str(s), (int(x), int(y)), self.cv2.FONT_HERSHEY_SIMPLEX, size, col, th, self.cv2.LINE_AA)

    def rect(self, img, x1, y1, x2, y2, col, th=-1):
        self.cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, th)

    def segments(self, img, x, y, w, h, n, filled, on_col):
        gap = 6
        sw = (w - gap * (n - 1)) / n
        for i in range(n):
            x1 = x + i * (sw + gap)
            self.rect(img, x1, y, x1 + sw, y + h, on_col if i < filled else (62, 72, 82))

    def video_overlay(self, s, vid):
        vid = vid.copy()
        msg = None
        if s.link_wait > 0.5 and s.state != "RESET":
            msg = "Waiting for sensor data (check USB, finger on pulse sensor)"
        elif s.state == "CAL":
            msg = f"Measuring resting heart rate: sit still ({max(0, s.cal_s - s.cal_t):.0f} s)"
        elif s.state == "RECOV":
            msg = ("Recovered. Press SPACE to continue" if s.ready
                   else "Recovery: breathe slowly with the buzz")
        if msg:
            self.rect(vid, 12, 12, vid.shape[1] - 12, 48, (0, 0, 0))
            self.txt(vid, msg, 22, 36, 0.5)
        if s.fade > 0:
            vid = self.cv2.convertScaleAbs(vid, alpha=1 - s.fade)
        return vid

    def graph(self, img, x1, y1, x2, y2, data, lo, hi, col):
        self.rect(img, x1, y1, x2, y2, (14, 17, 21))
        w, h = x2 - x1, y2 - y1
        yy = lambda v: int(y2 - h * float(np.clip((v - lo) / (hi - lo), 0, 1)))
        self.rect(img, x1, yy(HIGH_T), x2, yy(LOW_T), (45, 85, 50))            # target zone band
        n = len(data)
        if n > 1:
            pts = [(int(x1 + w * i / max(1, n - 1)), yy(v)) for i, v in enumerate(data)]
            self.cv2.polylines(img, [np.array(pts, np.int32)], False, col, 2, self.cv2.LINE_AA)
        self.rect(img, x1, y1, x2, y2, (75, 85, 95), 1)

    def render(self, s, vid, vh):
        img = np.full((CH, CW, 3), BG, np.uint8)
        self.rect(img, 0, 0, CW, 46, PANEL)
        self.txt(img, "ADAPTIVE EXPOSURE THERAPY SIMULATION", 20, 30, 0.7, th=2)
        self.txt(img, f"{'Adaptive' if s.adaptive else 'Fixed'} mode  |  {mmss(s.t)}", 880, 30, 0.55)

        # ---------------- left: what the patient sees and feels ----------------
        x, y = 20, 62
        img[y:y + vh, x:x + VW] = self.cv2.resize(vid, (VW, vh))
        self.rect(img, x, y, x + VW, y + vh, (100, 110, 120), 1)
        yy = y + vh + 34
        if s.state == "EXPO":
            lvl_text, lvl_fill = f"{s.level + 1} / 5  -  {LEVEL_NAMES[s.level]}", s.level + 1
        elif s.state == "CAL":
            lvl_text, lvl_fill = "not started yet", 0
        else:
            lvl_text, lvl_fill = "paused (scene closed)", 0
        self.txt(img, f"EXPOSURE LEVEL  {lvl_text}", 20, yy, 0.58, th=2)
        self.segments(img, 20, yy + 12, VW, 18, 5, lvl_fill, (70, 170, 245))
        yy += 74
        if s.state == "EXPO":
            vib, filled = f"level {s.level + 1} / 5", s.level + 1
        elif s.state == "RECOV":
            vib, filled = "slow breathing pattern", 0
        else:
            vib, filled = "off", 0
        self.txt(img, f"PHONE VIBRATION  -  {vib}", 20, yy, 0.58, th=2)
        self.segments(img, 20, yy + 12, VW, 18, 5, filled, (0, 200, 225))
        self.txt(img, s.source, 20, CH - 40, 0.45, DIM)
        rx, rw = 650, CW - 20 - 650
        if s.state == "CAL":
            bt, bc = "MEASURING BASELINE", LIGHT
        elif s.state == "RESET":
            bt, bc = "SAFETY RESET", RED
        elif s.state == "RECOV":
            bt, bc = ("RECOVERED - PRESS SPACE" if s.ready else "RECOVERY"), LIGHT
        elif not s.adaptive:
            bt, bc = "FIXED MODE - NO ADAPTATION", BLUE
        elif s.goal_t:
            bt, bc = "GOAL REACHED - PRESS Q TO FINISH", GREEN
        else:
            bt, bc = {"in": ("IN TARGET ZONE", GREEN), "high": ("ABOVE TARGET ZONE", ORANGE),
                      "low": ("BELOW TARGET ZONE", BLUE)}[s.zone]
        self.rect(img, rx, 62, rx + rw, 104, bc)
        self.txt(img, bt, rx + 14, 89, 0.62, (15, 20, 24), 2)

        self.txt(img, "AROUSAL SCORE", rx, 140, 0.55, DIM)
        self.txt(img, f"{s.idx:.0f}", rx, 192, 1.7, th=3)
        self.txt(img, "/ 100", rx + 100, 192, 0.6, DIM)
        self.rect(img, rx, 208, rx + rw, 230, (62, 72, 82))
        self.rect(img, rx + rw * LOW_T / 100, 208, rx + rw * HIGH_T / 100, 230, (70, 140, 75))
        mx = rx + rw * min(100, s.idx) / 100
        self.rect(img, mx - 3, 203, mx + 3, 235, (250, 250, 250))
        self.txt(img, f"target zone {LOW_T}-{HIGH_T}", rx + rw * LOW_T / 100, 252, 0.45, (150, 215, 150))

        self.txt(img, f"HEART RATE  {s.HR:.0f} bpm", rx, 292, 0.62, th=2)
        self.txt(img, f"(resting {s.hb:.0f} bpm)" if s.hb else "", rx + 250, 292, 0.5, DIM)

        self.txt(img, "AROUSAL OVER TIME (last 2 minutes)", rx, 336, 0.5, DIM)
        self.graph(img, rx, 346, rx + rw, 476, s.idx_hist, 0, 100, (255, 225, 140))

        self.txt(img, "SYSTEM ACTION", rx, 512, 0.5, DIM)
        self.txt(img, s.ctrl_msg[:48], rx, 540, 0.6, (160, 215, 245), 1)

        self.txt(img, "F mild scare   P strong scare   R safety reset   A adaptive/fixed   SPACE resume   Q quit",
                 20, CH - 14, 0.45, DIM)
        return img

class VideoSource:

    def __init__(self, cv2, path):
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(path)
        self.ok = self.cap.isOpened() and self.cap.get(cv2.CAP_PROP_FRAME_COUNT) > 1
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.ok else 0
        self.fps = (self.cap.get(cv2.CAP_PROP_FPS) or 30.0) if self.ok else 30.0
        self.length = self.n / self.fps if self.ok else 0.0
        w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) if self.ok else 16
        h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) if self.ok else 9
        self.vh = max(1, int(VW * h / w))
        self.last_i, self.last = -10, None

    def frame(self, t):
        if not self.ok:
            return np.zeros((self.vh, VW, 3), np.uint8)
        i = int(min(max(t * self.fps, 0), self.n - 1))
        if i != self.last_i:
            if i != self.last_i + 1:
                self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = self.cap.read()
            if ok:
                self.last_i, self.last = i, self.cv2.resize(fr, (VW, self.vh))
        return self.last if self.last is not None else np.zeros((self.vh, VW, 3), np.uint8)


def run_gui(args):
    import cv2
    src = VideoSource(cv2, args.video)
    if not src.ok:
        sys.exit(f"Cannot open video '{args.video}'. Put it beside vret_sim.py or pass --video <file>.")

    use_hw = args.hardware
    s = Session(adaptive=not args.fixed, seed=args.seed, video_len=src.length,
                cal_s=CAL_S_HW if use_hw else CAL_S,
                hr_span=HW_HR_SPAN if use_hw else HR_SPAN,
                gsr_span=HW_GSR_SPAN_US if use_hw else GSR_SPAN_US,
                source="Real sensors (ESP32)" if use_hw else f"Simulated patient ({args.profile} profile)",
                profile=args.profile)

    sensors = None
    if use_hw:
        try:
            sensors = SerialSensors(args.port)
        except Exception as e:
            sys.exit(f"Cannot open serial port {args.port}: {e}\n"
                     "Close the Serial Monitor/Plotter, check the port, or run without --hardware for the simulated patient.")
        s.sensor_hook = sensors.read
        print(f"Hardware mode on {args.port}; the baseline takes {CAL_S_HW} s once a heartbeat is detected.")

    phone = None
    if args.phone:
        phone = PhoneHaptics()
        phone.start()

    dash = Dashboard(cv2)
    title = "Adaptive exposure therapy simulation"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    prev = time.time()
    try:
        while True:
            now = time.time()
            real_dt = min(now - prev, 0.1)
            prev = now
            sim_dt = real_dt if use_hw else real_dt * args.speed
            n = max(1, int(math.ceil(sim_dt / 0.1)))
            for _ in range(n):
                s.step(sim_dt / n)
            if phone:
                phone.update(s)

            vid = dash.video_overlay(s, src.frame(s.video_time))
            cv2.imshow(title, dash.render(s, vid, src.vh))

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), ord("Q"), 27):
                break
            if k == 32:
                s.resume()
            elif k in (ord("f"), ord("F")) and not use_hw:
                s.scare()
            elif k in (ord("p"), ord("P")) and not use_hw:
                s.panic()
            elif k in (ord("r"), ord("R")):
                s.reset_now()
            elif k in (ord("a"), ord("A")):
                s.toggle_mode()
            elif ord("1") <= k <= ord("9"):
                s.suds((k - ord("0")) * 10)
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if sensors:
            sensors.close()
        if phone:
            phone.stop()
        cv2.destroyAllWindows()
        if s.t_expo >= 3.0:
            path = save_session_outputs(s, args.out, save_raw=args.save_raw)
            print(f"Session report saved: {path}")
            print(f"Summary of all sessions: {os.path.join(args.out, 'sessions_summary.csv')}")
            if not args.no_open:
                webbrowser.open("file:///" + os.path.abspath(path).replace("\\", "/"))
        else:
            print("Session was too short to report (less than 3 seconds of exposure), nothing saved.")


def simulate_run(adaptive, profile, seed, minutes, scare_at, panic_at):
    s = Session(adaptive=adaptive, seed=seed, profile=profile,
                source=f"Simulated patient ({profile} profile)")
    dt = 0.1
    scares, panics = sorted(scare_at), sorted(panic_at)
    for _ in range(int(minutes * 60 / dt)):
        s.step(dt)
        if s.state == "RECOV" and s.ready:
            s.resume()                                     # simulated operator presses SPACE
        if scares and s.t >= scares[0] and s.state == "EXPO":
            s.scare()
            scares.pop(0)
        if panics and s.t >= panics[0] and s.state == "EXPO":
            s.panic()
            panics.pop(0)
    return s


def run_batch(profiles, with_fixed, args, prefix, png):
    runs = []
    for prof in profiles:
        for adaptive in ([True, False] if with_fixed else [True]):
            s = simulate_run(adaptive, prof, args.seed, args.minutes, args.scare_at, args.panic_at)
            path = save_session_outputs(s, args.out, save_raw=args.save_raw, prefix=prefix)
            label = f"{prof} / {'adaptive' if adaptive else 'fixed'}"
            runs.append((label, s))
            print(f"{label:<22} -> {path}")

    print(f"\n{args.minutes:g} min per run, seed {args.seed}, scare at {args.scare_at}, panic at {args.panic_at}\n")
    print(f"{'Metric':<26}" + "".join(f"{lab:>22}" for lab, _ in runs))
    metrics = [("Safety resets", lambda s: s.resets),
               ("Peak heart rate", lambda s: f"{s.max_hr:.0f} bpm"),
               ("Time in target zone", lambda s: f"{s.pct_target:.0f}%"),
               ("Highest level reached", lambda s: f"{s.max_level + 1} / 5")]
    for name, fn in metrics:
        print(f"{name:<26}" + "".join(f"{str(fn(s)):>22}" for _, s in runs))
    print(f"\nReports and sessions_summary.csv are in: {args.out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        for label, s in runs:
            t = [r[0] for r in s.samples]
            ax[0].plot(t, [r[2] for r in s.samples], label=label, alpha=0.85)
            ax[1].plot(t, [r[6] for r in s.samples], label=label, alpha=0.85)
            ax[2].step(t, [r[7] for r in s.samples], where="post", label=label, alpha=0.85)
        ax[1].axhspan(LOW_T, HIGH_T, color="green", alpha=0.12)
        ax[0].set_ylabel("Heart rate (bpm)")
        ax[1].set_ylabel("Arousal score (green = target zone)")
        ax[2].set_ylabel("Exposure level (1-5)")
        ax[2].set_xlabel("Time (s)")
        ax[0].legend(loc="upper left", fontsize=8)
        plt.tight_layout()
        plt.savefig(png, dpi=180)
        print(f"Saved {png}")
    except ImportError:
        print("Install matplotlib for the comparison figure: pip install matplotlib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Adaptive exposure + haptic feedback simulator")
    ap.add_argument("--video", default=VIDEO_DEFAULT)
    ap.add_argument("--fixed", action="store_true", help="start in fixed mode (full exposure, no adaptation)")
    ap.add_argument("--speed", type=float, default=2.0, help="simulation speed multiplier (simulated patient only)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--profile", default="moderate", choices=sorted(PROFILES), help="simulated patient type")
    ap.add_argument("--hardware", action="store_true", help="use real sensors from the ESP32")
    ap.add_argument("--port", default=SERIAL_PORT)
    ap.add_argument("--phone", action="store_true", help="send vibration cues to an Android phone")
    ap.add_argument("--out", default=OUT_DIR_DEFAULT, help="folder for the session reports")
    ap.add_argument("--save-raw", action="store_true", help="also save raw numbers (CSV) and the event list (TXT)")
    ap.add_argument("--no-open", action="store_true", help="do not open the report in the browser at the end")
    ap.add_argument("--compare", action="store_true", help="adaptive vs fixed for one profile (headless)")
    ap.add_argument("--batch", nargs="*", metavar="PROFILE", help="run several simulated patients (headless)")
    ap.add_argument("--with-fixed", action="store_true", help="with --batch, also run a fixed-mode session per profile")
    ap.add_argument("--minutes", type=float, default=8.0)
    ap.add_argument("--scare-at", type=float, nargs="*", default=[240.0])
    ap.add_argument("--panic-at", type=float, nargs="*", default=[])
    args = ap.parse_args()
    if args.batch is not None:
        chosen = args.batch or DEFAULT_BATCH
        bad = [p for p in chosen if p not in PROFILES]
        if bad:
            sys.exit(f"Unknown profile(s): {', '.join(bad)}. Choose from: {', '.join(sorted(PROFILES))}")
        run_batch(chosen, args.with_fixed, args, "batch", "batch_results.png")
    elif args.compare:
        run_batch([args.profile], True, args, "compare", "results.png")
    else:
        run_gui(args)