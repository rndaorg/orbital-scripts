import streamlit as st
import numpy as np
import plotly.graph_objects as go

from astropy import units as u
from astropy.time import Time
from poliastro.bodies import Sun, Earth, Mars, Venus
from poliastro.twobody import Orbit
from poliastro.iod import izzo
from scipy.optimize import differential_evolution

# -----------------------------
# Lambert
# -----------------------------
def lambert(r1, r2, tof):
    (v1, v2), = izzo.lambert(Sun.k, r1, r2, tof)
    return v1, v2

# -----------------------------
# Flyby physics
# -----------------------------
def turning_angle(v_inf, rp, mu):
    v_inf = v_inf.to(u.km/u.s).value
    rp = rp.to(u.km).value
    mu = mu.to(u.km**3 / u.s**2).value
    return 2 * np.arcsin(1 / (1 + (rp * v_inf**2) / mu))

def flyby_penalty(v_inf_in, v_inf_out, mu, rp):
    vin = np.linalg.norm(v_inf_in)
    vout = np.linalg.norm(v_inf_out)

    cos_d = np.dot(v_inf_in, v_inf_out) / (vin * vout)
    delta_geom = np.arccos(np.clip(cos_d, -1, 1))
    delta_phys = turning_angle(vin * u.km/u.s, rp, mu)

    return abs(delta_geom - delta_phys)

# -----------------------------
# Build trajectory sequence
# -----------------------------
def build_sequence(use_v_dep, use_v_arr):
    seq = ["Earth"]

    if use_v_dep:
        seq.append("Venus")

    seq.append("Mars")

    if use_v_arr:
        seq.append("Venus")

    seq.append("Earth")
    return seq

# -----------------------------
# Evaluate trajectory
# -----------------------------
def evaluate(x, seq, rp_mars, rp_venus):

    epochs = [Time(start_date) + x[0] * u.day]
    idx = 1

    # build epochs
    for _ in range(len(seq) - 1):
        epochs.append(epochs[-1] + x[idx] * u.day)
        idx += 1

    bodies = {
        "Earth": Earth,
        "Mars": Mars,
        "Venus": Venus
    }

    r = []
    v = []

    for body, ep in zip(seq, epochs):
        ri, vi = Orbit.from_body_ephem(bodies[body], ep).rv()
        r.append(ri)
        v.append(vi)

    total_dv = 0
    penalties = 0

    v_inf_prev = None

    for i in range(len(seq) - 1):
        v_dep, v_arr = lambert(r[i], r[i+1], epochs[i+1] - epochs[i])

        if i == 0:
            dv = np.linalg.norm((v_dep - v[i]).to(u.km/u.s).value)
        else:
            dv = np.linalg.norm((v_dep - v_prev_arr).to(u.km/u.s).value)

        total_dv += dv

        v_inf_in = (v_arr - v[i+1]).value

        if v_inf_prev is not None:
            if seq[i] == "Mars":
                penalties += flyby_penalty(v_inf_prev, (v_dep - v[i]).value, Mars.k, rp_mars * u.km)
            elif seq[i] == "Venus":
                penalties += flyby_penalty(v_inf_prev, (v_dep - v[i]).value, Venus.k, rp_venus * u.km)

        v_inf_prev = v_inf_in
        v_prev_arr = v_arr

    # Earth arrival velocity
    v_inf_earth = np.linalg.norm((v_arr - v[-1]).to(u.km/u.s).value)

    return total_dv, v_inf_earth, penalties

# -----------------------------
# Cost
# -----------------------------
def cost(x):
    try:
        dv, v_inf, pen = evaluate(x, seq, rp_mars, rp_venus)
        return dv + weight * v_inf + 1000 * pen
    except:
        return 1e6

# -----------------------------
# UI
# -----------------------------
st.title("🚀 Flexible Interplanetary Trajectory Optimizer")

start_date = st.date_input("Start Date", value=Time("2030-01-01").to_datetime())
start_date = Time(start_date)

# NEW toggles
use_v_dep = st.checkbox("Venus Flyby on Departure (E → V → M)", value=False)
use_v_arr = st.checkbox("Venus Flyby on Return (M → V → E)", value=True)

seq = build_sequence(use_v_dep, use_v_arr)

st.write(f"### Active Trajectory: {' → '.join(seq)}")

weight = st.slider("Weight on Earth arrival velocity", 0.0, 5.0, 2.0)

st.sidebar.header("Time Bounds")

t0_max = st.sidebar.slider("Launch offset", 100, 1000, 500)

# number of legs = len(seq)-1
num_legs = len(seq) - 1

tof_bounds = []
for i in range(num_legs):
    tof_bounds.append(st.sidebar.slider(f"Leg {i+1} TOF", 100, 400, (150, 300)))

rp_mars = st.sidebar.slider("Mars flyby radius", 3500, 10000, 6000)
rp_venus = st.sidebar.slider("Venus flyby radius", 6500, 15000, 9000)

# -----------------------------
# Optimization
# -----------------------------
if st.button("Optimize"):

    bounds = [(0, t0_max)] + tof_bounds

    result = differential_evolution(cost, bounds, maxiter=40)

    st.success("Optimization complete!")

    dv, v_inf, pen = evaluate(result.x, seq, rp_mars, rp_venus)

    st.write("### Results")
    st.write(f"Total Δv: {dv:.2f} km/s")
    st.write(f"Earth arrival v∞: {v_inf:.2f} km/s")
    st.write(f"Flyby penalty: {pen:.4f}")

# -----------------------------
# Plot
# -----------------------------
if st.button("Plot Trajectory"):

    try:
        x = result.x

        epochs = [start_date + x[0]*u.day]
        for i in range(num_legs):
            epochs.append(epochs[-1] + x[i+1]*u.day)

        bodies = {"Earth": Earth, "Mars": Mars, "Venus": Venus}

        xs, ys, zs = [], [], []

        for body, ep in zip(seq, epochs):
            r, _ = Orbit.from_body_ephem(bodies[body], ep).rv()
            xs.append(r[0].value)
            ys.append(r[1].value)
            zs.append(r[2].value)

        fig = go.Figure(data=[go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode='lines+markers'
        )])

        st.plotly_chart(fig)

    except:
        st.warning("Run optimization first!")
