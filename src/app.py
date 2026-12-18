import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify

from checks import (prepare, sharpness, brightness, frame_diff,
                    cell_sharpness, MoveDetector, ModelMonitor)
from faults import FAULTS

GRID = 3
BASELINE_FRAMES = 40
PERSIST = 3
FROZEN_THRESHOLD = 0.5
FROZEN_COUNT_LIMIT = 15
SHIFT_LIMIT = 30
MIN_REF_POINTS = 50
YOLO_EVERY = 3

app = Flask(__name__)

state = {"fault": None, "sev": 2, "score": 100, "problems": [], "model_problems": [],
         "root": "", "yolo_conf": 0.0, "yolo_count": 0.0,
         "learning": 0, "ready": False, "error": "", "relearn": False, "yolo_ready": False}
hist = deque(maxlen=120)
latest = {"jpg": None}
stop_evt = threading.Event()
cam_thread = {"t": None}
yolo_holder = {"monitor": None}


def cell_brightness(gray, grid=3):
    h, w = gray.shape
    ch, cw = h // grid, w // grid
    out = np.zeros((grid, grid))
    for r in range(grid):
        for c in range(grid):
            out[r, c] = gray[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw].mean()
    return out


def get_monitor():
    if yolo_holder["monitor"] is None:
        from ultralytics import YOLO
        yolo_holder["monitor"] = ModelMonitor(YOLO("yolov8n.pt"), conf=0.4, window=10, ratio=0.6)
    return yolo_holder["monitor"]


def diagnose(gray, base, frozen, mover, ref_points):
    s, b = sharpness(gray), brightness(gray)
    c, cb = cell_sharpness(gray, GRID), cell_brightness(gray, GRID)
    problems, penalty = [], 0

    dark = b < 0.5 * base["b"] or b < 40
    lowlight = b < 0.75 * base["b"]
    blurry = s < 15 or s < 0.4 * base["s"]
    noisy = s > 2.5 * base["s"]

    if frozen:
        problems.append("FROZEN FEED")
        penalty += 50
    if dark:
        problems.append("LOW LIGHT / COVERED")
        penalty += 40
    elif lowlight:
        problems.append("LOW LIGHT")
        penalty += 25
    elif b > 1.5 * base["b"] and b > 200:
        problems.append("GLARE")
        penalty += 20
    if blurry and not lowlight:
        problems.append("BLUR / DIRTY LENS")
        penalty += 30
    if noisy:
        problems.append("NOISE / SENSOR FAULT")
        penalty += 30
    if not lowlight and not blurry and not noisy:
        bad = []
        for r in range(GRID):
            for col in range(GRID):
                d = base["cb"][r, col] > 30 and cb[r, col] < 0.4 * base["cb"][r, col]
                sb = base["c"][r, col] >= 5 and c[r, col] < 0.25 * base["c"][r, col]
                if d or sb:
                    bad.append(r * GRID + col + 1)
        if bad:
            problems.append("PARTIAL BLOCK box " + ",".join(map(str, bad)))
            penalty += 20
        if ref_points >= MIN_REF_POINTS:
            shift = mover.shift(gray)
            if shift is None:
                problems.append("VIEW CHANGED")
                penalty += 30
            elif shift > SHIFT_LIMIT:
                problems.append(f"CAMERA MOVED ({shift:.0f}px)")
                penalty += 30
    return problems, penalty


def worker():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        state["error"] = "Webcam not found. Close other programs using the camera."
        return
    try:
        monitor = get_monitor()
        state["yolo_ready"] = True
    except Exception as e:
        monitor = None
        state["yolo_ready"] = False
        print("YOLO load failed:", e)

    mover = MoveDetector()
    if monitor:
        monitor.reset()
    bl, base, streak, ref_points = [], None, 0, 0
    prev_gray, frozen_counter, idx = None, 0, 0

    while not stop_evt.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue
        idx += 1

        if state["relearn"]:
            bl, base, streak, ref_points = [], None, 0, 0
            hist.clear()
            if monitor:
                monitor.reset()
            state.update(relearn=False, ready=False, learning=0, problems=[],
                         model_problems=[], root="", score=100)

        small, gray = prepare(frame)
        diff = frame_diff(prev_gray, gray)
        prev_gray = gray
        frozen_counter = frozen_counter + 1 if diff < FROZEN_THRESHOLD else 0

        fault = state["fault"]
        shown = FAULTS[fault](frame, state["sev"]) if (fault and base is not None) else frame

        if monitor and idx % YOLO_EVERY == 0:
            monitor.update(shown)

        if base is None:
            bl.append((sharpness(gray), brightness(gray),
                       cell_sharpness(gray, GRID), cell_brightness(gray, GRID)))
            state["learning"] = int(100 * len(bl) / BASELINE_FRAMES)
            if len(bl) >= BASELINE_FRAMES:
                base = {"s": np.mean([x[0] for x in bl]), "b": np.mean([x[1] for x in bl]),
                        "c": np.mean([x[2] for x in bl], axis=0),
                        "cb": np.mean([x[3] for x in bl], axis=0)}
                ref_points = mover.set_reference(gray)
                if monitor:
                    monitor.finish_baseline()
                frozen_counter = 0
                state["ready"] = True
        else:
            _, sgray = prepare(shown)
            frozen = frozen_counter >= FROZEN_COUNT_LIMIT
            problems, penalty = diagnose(sgray, base, frozen, mover, ref_points)
            streak = streak + 1 if problems else 0
            if streak < PERSIST:
                problems, penalty = [], 0

            model_problems = monitor.degraded() if monitor else []
            if model_problems:
                penalty += 25
            if problems and model_problems:
                root = "ROOT CAUSE: camera fault is degrading the AI model"
            elif model_problems:
                root = "AI degraded but camera OK: possible new scene or objects"
            elif problems:
                root = "Camera fault detected, AI not affected yet"
            else:
                root = "All systems healthy"

            state["score"] = max(0, 100 - penalty)
            state["problems"] = problems
            state["model_problems"] = model_problems
            state["root"] = root
            hist.append(state["score"])

        if monitor:
            rc, rn = monitor.rolling()
            state["yolo_conf"], state["yolo_count"] = round(rc, 2), round(rn, 1)
            monitor.draw(shown)

        out = cv2.resize(shown, (640, 480))
        ok, buf = cv2.imencode(".jpg", out)
        if ok:
            latest["jpg"] = buf.tobytes()

    cap.release()
    state.update(ready=False, learning=0, problems=[], model_problems=[], root="", score=100)
    latest["jpg"] = None


def stream():
    while True:
        if latest["jpg"] is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + latest["jpg"] + b"\r\n")
        time.sleep(0.04)


@app.route("/video")
def video():
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    alive = bool(cam_thread["t"] and cam_thread["t"].is_alive())
    return jsonify({**state, "cam": alive, "hist": list(hist)})


@app.route("/camera/start")
def camera_start():
    t = cam_thread["t"]
    if t is None or not t.is_alive():
        stop_evt.clear()
        state.update(error="", ready=False, learning=0, relearn=False)
        cam_thread["t"] = threading.Thread(target=worker, daemon=True)
        cam_thread["t"].start()
    return jsonify(ok=True)


@app.route("/camera/stop")
def camera_stop():
    stop_evt.set()
    return jsonify(ok=True)


@app.route("/fault/<name>")
def set_fault(name):
    if name in FAULTS:
        state["fault"] = name
    return jsonify(ok=True)


@app.route("/clear")
def clear():
    state["fault"] = None
    return jsonify(ok=True)


@app.route("/sev/<int:n>")
def set_sev(n):
    if n in (1, 2, 3):
        state["sev"] = n
    return jsonify(ok=True)


@app.route("/relearn")
def relearn():
    state["relearn"] = True
    return jsonify(ok=True)


@app.route("/")
def index():
    return Path(__file__).with_name("page.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    print("Open in browser: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, threaded=True, debug=False)