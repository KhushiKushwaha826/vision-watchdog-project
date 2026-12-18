import time
import cv2
import numpy as np
import streamlit as st
from checks import prepare, sharpness, brightness, cell_sharpness
from faults import FAULTS

GRID = 3
BASELINE_FRAMES = 40
PERSIST = 3

st.set_page_config(page_title="Vision Watchdog", layout="wide")
st.title("Vision Watchdog: is your camera still trustworthy?")


def cell_brightness(gray, grid=3):
    h, w = gray.shape
    ch, cw = h // grid, w // grid
    out = np.zeros((grid, grid))
    for r in range(grid):
        for c in range(grid):
            out[r, c] = gray[r*ch:(r+1)*ch, c*cw:(c+1)*cw].mean()
    return out


def diagnose(frame, base):
    _, g = prepare(frame)
    s, b = sharpness(g), brightness(g)
    c, cb = cell_sharpness(g, GRID), cell_brightness(g, GRID)
    problems, penalty = [], 0

    dark = b < 0.5 * base["b"] or b < 40
    lowlight = b < 0.75 * base["b"]
    blurry = s < 15 or s < 0.4 * base["s"]
    noisy = s > 2.5 * base["s"]

    if dark:
        problems.append("LOW LIGHT / COVERED"); penalty += 40
    elif lowlight:
        problems.append("LOW LIGHT"); penalty += 25
    if blurry and not lowlight:
        problems.append("BLUR / DIRTY LENS"); penalty += 30
    if noisy:
        problems.append("NOISE / SENSOR FAULT"); penalty += 30
    if not lowlight and not blurry and not noisy:
        bad = []
        for r in range(GRID):
            for col in range(GRID):
                d = base["cb"][r, col] > 30 and cb[r, col] < 0.4 * base["cb"][r, col]
                sb = base["c"][r, col] >= 5 and c[r, col] < 0.25 * base["c"][r, col]
                if d or sb:
                    bad.append(r * GRID + col + 1)
        if bad:
            problems.append("PARTIAL BLOCK box " + ",".join(map(str, bad))); penalty += 20
    return problems, penalty


# ---------- state ----------
ss = st.session_state
for k, v in {"run": False, "fault": None, "sev": 2, "hist": [], "bl": [], "base": None, "streak": 0}.items():
    ss.setdefault(k, v)

# ---------- sidebar controls ----------
st.sidebar.header("Controls")
if st.sidebar.button("Start / Restart (learn baseline)"):
    ss.update(run=True, fault=None, hist=[], bl=[], base=None, streak=0)
if st.sidebar.button("Stop"):
    ss.run = False
st.sidebar.subheader("Inject a fault")
ss.sev = st.sidebar.slider("Severity", 1, 3, ss.sev)
cols = st.sidebar.columns(2)
for i, name in enumerate(FAULTS):
    if cols[i % 2].button(name.capitalize()):
        ss.fault = name
if st.sidebar.button("Clear fault"):
    ss.fault = None
st.sidebar.write(f"Active fault: **{ss.fault or 'none'}**")

left, right = st.columns([3, 2])
video_box = left.empty()
score_box = right.empty()
reason_box = right.empty()
chart_box = right.empty()

if not ss.run:
    st.info("Press **Start / Restart** in the sidebar. Sit still for 2-3 seconds while it learns what 'normal' looks like.")
else:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Webcam not found. Close other apps using the camera.")
    else:
        t_end = time.time() + 600
        while ss.run and time.time() < t_end:
            ret, frame = cap.read()
            if not ret:
                continue
            if ss.base is None:
                _, g = prepare(frame)
                ss.bl.append((sharpness(g), brightness(g), cell_sharpness(g, GRID), cell_brightness(g, GRID)))
                video_box.image(frame, channels="BGR", caption=f"Learning baseline {len(ss.bl)}/{BASELINE_FRAMES}")
                if len(ss.bl) >= BASELINE_FRAMES:
                    ss.base = {"s": np.mean([x[0] for x in ss.bl]), "b": np.mean([x[1] for x in ss.bl]),
                               "c": np.mean([x[2] for x in ss.bl], axis=0), "cb": np.mean([x[3] for x in ss.bl], axis=0)}
                continue

            shown = FAULTS[ss.fault](frame, ss.sev) if ss.fault else frame
            problems, penalty = diagnose(shown, ss.base)
            ss.streak = ss.streak + 1 if problems else 0
            if ss.streak < PERSIST:
                problems, penalty = [], 0
            score = max(0, 100 - penalty)
            ss.hist.append(score)

            video_box.image(shown, channels="BGR")
            icon = "🟢" if score >= 80 else ("🟡" if score >= 50 else "🔴")
            score_box.metric("Health score", f"{icon} {score}")
            reason_box.write("**Problems:** " + (", ".join(problems) if problems else "none, camera healthy"))
            chart_box.line_chart(ss.hist[-150:])
        cap.release()