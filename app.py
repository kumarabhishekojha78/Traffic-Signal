import pandas as pd
import streamlit as st
from PIL import Image
import numpy as np
import time
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from planner import compute_signal_plan, deduplicate_movements
try:
    from detect_arms import detect_arms_from_image_bgr
    opencv_available = True
except Exception:
    detect_arms_from_image_bgr = None
    opencv_available = False

st.set_page_config(page_title="Traffic Signal Planner + Animation", layout="wide")
st.title("🚦 Traffic Signal Planner — detect ➜ plan ➜ animate")

# ---------------------- Sidebar controls ----------------------
st.sidebar.header("Timing Parameters")
sat_flow_per_lane = st.sidebar.number_input("Saturation flow (veh/hr/lane)", 1000, 3000, 1800, step=50)
yellow = st.sidebar.number_input("Yellow (s)", 3.0, 6.0, 4.0, step=0.5)
all_red = st.sidebar.number_input("All-Red (s)", 0.0, 5.0, 2.0, step=0.5)
min_green = st.sidebar.number_input("Min Green (s)", 4.0, 20.0, 6.0, step=1.0)
emergency_preempt = st.sidebar.checkbox("Emergency Preemption", value=True)
max_emergency_green = st.sidebar.number_input("Max Emergency Green (s)", 10.0, 120.0, 40.0, step=5.0)

st.sidebar.header("Detection tuning (satellite images)")
min_line_length = st.sidebar.slider("Min line length (px)", 30, 300, 120, step=10)
hough_thresh = st.sidebar.slider("Hough vote threshold", 30, 200, 80, step=5)
min_lines_per_arm = st.sidebar.slider("Min lines per arm", 1, 25, 8, step=1)

# ---------------------- Upload / Detect ----------------------
upload = st.file_uploader("Upload intersection image (jpg/png)", type=["png","jpg","jpeg"])
manual_add = st.checkbox("Or skip detection and add arms manually", value=False)

detected_arms = []
image_np = None
debug_vis = None

if upload is not None and not manual_add:
    image = Image.open(upload).convert('RGB')
    image_np = np.array(image)[:, :, ::-1]  # BGR for OpenCV
    st.image(image, caption="Uploaded image", use_column_width=True)
    if opencv_available:
        with st.spinner("Detecting arms..."):
            out = detect_arms_from_image_bgr(
                image_np,
                debug=True,
                min_line_length=int(min_line_length),
                hough_thresh=int(hough_thresh),
                min_lines_per_arm=int(min_lines_per_arm)
            )
            if isinstance(out, tuple):
                arms, debug_vis = out
            else:
                arms, debug_vis = out, None
        if arms:
            st.success(f"Detected {len(arms)} unique arms.")
            detected_arms = arms
        else:
            st.warning("No arms detected. Try adjusting sliders.")
        if debug_vis is not None:
            st.image(debug_vis[:, :, ::-1], caption="Detection overlay", use_column_width=True)
    else:
        st.warning("OpenCV not available — run locally to use detection.")

# ---------------------- Movement Input ----------------------
arms_input = []
if manual_add or detected_arms:
    st.subheader("Arms & Movements")
    if detected_arms:
        for i, a in enumerate(detected_arms):
            for movement_type in ["Straight", "Left Turn", "Right Turn"]:
                st.markdown(f"**Arm {i+1} — {a['direction_guess']} — {movement_type}**")
                col1, col2, col3 = st.columns(3)
                with col1:
                    direction = st.selectbox(
                        f"Direction Arm#{i+1} {movement_type}",
                        options=["North","East","South","West"],
                        index=["North","East","South","West"].index(a['direction_guess']),
                        key=f"dir_{i}_{movement_type}")
                    lanes = st.number_input(f"Lanes", min_value=1, max_value=6, value=2, key=f"lanes_{i}_{movement_type}")
                with col2:
                    demand = st.number_input(f"Demand (veh/hr)", min_value=0, value=500, step=50, key=f"d_{i}_{movement_type}")
                    weather = st.selectbox(f"Weather", options=["Clear","Rain","Fog","Snow","Other"], index=0, key=f"w_{i}_{movement_type}")
                with col3:
                    roadwork = st.selectbox(f"Roadwork", options=["No","Partial","Full"], index=0, key=f"r_{i}_{movement_type}")
                    emergency = st.checkbox(f"Emergency", value=False, key=f"e_{i}_{movement_type}")
                arms_input.append({
                    "direction": direction,
                    "movement": movement_type,
                    "lanes": int(lanes),
                    "demand": float(demand),
                    "weather": weather,
                    "roadwork": roadwork,
                    "emergency": bool(emergency)
                })

# ---------------------- Session State for Plan ----------------------
if "plan" not in st.session_state:
    st.session_state.plan = None

# ---------------------- Compute plan ----------------------
if arms_input and st.button("Compute Signal Plan"):
    try:
        arms_input = deduplicate_movements(arms_input)
        plan, meta = compute_signal_plan(
            arms_input,
            sat_flow_per_lane=sat_flow_per_lane,
            yellow=yellow,
            all_red=all_red,
            min_green=min_green,
            use_webster=True,
            override_cycle=None,
            merge_threshold=0.05,
            emergency_preempt=emergency_preempt,
            max_emergency_green=max_emergency_green
        )
        st.session_state.plan = plan  # store plan in session
        st.success("Plan computed.")
        st.json(meta)
        st.dataframe(pd.DataFrame(plan), use_container_width=True)
    except Exception as ex:
        st.error(f"Error computing plan: {ex}")

# ---------------------- Animation helpers ----------------------
def bulb_positions(direction):
    if direction == "North":
        return {"Left Turn": (-1.8, 8), "Straight": (0, 8), "Right Turn": (1.8, 8)}
    if direction == "South":
        return {"Left Turn": (1.8, -8), "Straight": (0, -8), "Right Turn": (-1.8, -8)}
    if direction == "East":
        return {"Left Turn": (8, -1.8), "Straight": (8, 0), "Right Turn": (8, 1.8)}
    if direction == "West":
        return {"Left Turn": (-8, 1.8), "Straight": (-8, 0), "Right Turn": (-8, -1.8)}

def draw_intersection(active_movements, phase_state, title_note=""):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    ax.set_aspect('equal')
    ax.axis("off")

    # Roads
    ax.add_patch(patches.Rectangle((-3, -10), 6, 20, facecolor="gray"))
    ax.add_patch(patches.Rectangle((-10, -3), 20, 6, facecolor="gray"))

    for d in ["North","East","South","West"]:
        pos_map = bulb_positions(d)
        for mov, (x, y) in pos_map.items():
            if (d, mov) in active_movements:
                color = "green" if phase_state == "GREEN" else ("yellow" if phase_state == "YELLOW" else "red")
            else:
                color = "red"
            ax.add_patch(patches.Circle((x, y), radius=0.7, facecolor=color, edgecolor="black"))

    ax.set_title(title_note)
    return fig

def run_animation(plan_rows, yellow_s, all_red_s):
    placeholder = st.empty()
    for m in plan_rows:
        active = {(m["direction"], m["movement"])}
        # GREEN
        for sec in range(int(m["green"]), 0, -1):
            with placeholder.container():
                fig = draw_intersection(active, "GREEN", f"{m['direction']} {m['movement']} — GREEN ({sec}s)")
                st.pyplot(fig)
            time.sleep(1)
        # YELLOW
        for sec in range(int(yellow_s), 0, -1):
            with placeholder.container():
                fig = draw_intersection(active, "YELLOW", f"{m['direction']} {m['movement']} — YELLOW ({sec}s)")
                st.pyplot(fig)
            time.sleep(1)
        # ALL RED
        for sec in range(int(all_red_s), 0, -1):
            with placeholder.container():
                fig = draw_intersection(set(), "RED", f"ALL RED ({sec}s)")
                st.pyplot(fig)
            time.sleep(1)

# ---------------------- Animate ----------------------
if st.session_state.plan:
    if st.button("Start Traffic Animation"):
        run_animation(st.session_state.plan, yellow, all_red)
