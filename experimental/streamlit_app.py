"""Interactive, supervised FD-PRC shock-recovery explorer."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from experimental.demo import SIGNALS, simulate_demo


st.set_page_config(page_title="FD-PRC recovery explorer", layout="wide")
st.title("FD-PRC recovery explorer")
st.write(
    "Predict the next sample of an unperturbed signal from a stream with one "
    "shocked input. Change a control to rerun the experiment."
)

with st.sidebar:
    st.header("Experiment")
    signal_type = st.selectbox("Signal type", list(SIGNALS))
    noise = st.slider("Noise level", 0.0, 0.3, 0.03, 0.01)
    shock_amplitude = st.slider("Shock amplitude", 0.0, 20.0, 8.0, 0.5)
    shock_at = st.slider("Shock injection time (input step)", 250, 798, 400)
    gamma = st.slider("Reservoir gamma", 0.0, 2.0, 0.35, 0.05)
    spectral_radius = st.slider("Spectral radius", 0.0, 1.0, 0.95, 0.05)
    healing = st.toggle("HealingLayer", value=True)

result = simulate_demo(signal_type, noise, shock_amplitude, shock_at,
                       gamma, spectral_radius, healing)
st.caption(
    "The first 240 inputs fit feature scaling and initialize a one-pass Hebbian "
    "readout. Thereafter each prediction is made before its target is revealed "
    "and used for one online update. The target is the noisy signal without "
    "the injected input shock; this is supervised recovery, not autonomous prediction."
)
visible_until = st.slider("Replay through target step", 241, 799, 799)
steps = np.arange(len(result["target"]))
valid = (steps > result["train_len"]) & (steps <= visible_until)
trajectory = result["trajectory"][steps[valid] - 1]
data = pd.DataFrame({
    "step": steps[valid],
    "Target": result["target"][valid],
    "Prediction": result["prediction"][valid],
    "Absolute error": result["error"][valid],
    "Real": trajectory.real,
    "Imaginary": trajectory.imag,
})
marker = pd.DataFrame({"step": [shock_at + 1] if visible_until > shock_at else []})
rule = alt.Chart(marker).mark_rule(color="#f59e0b", strokeDash=[6, 4]).encode(x="step:Q")

st.subheader("True vs. predicted")
st.caption("The marker is at the target step following the shocked input.")
signal_chart = alt.Chart(data).transform_fold(
    ["Target", "Prediction"], as_=["Series", "Value"],
).mark_line().encode(
    x=alt.X("step:Q", title="Target time step"),
    y=alt.Y("Value:Q", title="Signal", scale=alt.Scale(zero=False)),
    color="Series:N", tooltip=["step:Q", "Series:N", alt.Tooltip("Value:Q", format=".4f")],
)
st.altair_chart((signal_chart + rule).interactive())

st.subheader("Prediction error / recovery")
error_chart = alt.Chart(data).mark_line(color="#ef4444").encode(
    x=alt.X("step:Q", title="Target time step"),
    y=alt.Y("Absolute error:Q", title="Absolute error"),
    tooltip=["step:Q", alt.Tooltip("Absolute error:Q", format=".4f")],
)
st.altair_chart((error_chart + rule).interactive())

st.subheader("Reservoir phase-space trajectory")
st.caption("Real and imaginary parts of the first reservoir state component used for each prediction.")
phase = alt.Chart(data).mark_line().encode(
    x=alt.X("Real:Q", scale=alt.Scale(zero=False)),
    y=alt.Y("Imaginary:Q", scale=alt.Scale(zero=False)),
    order="step:Q", color=alt.Color("step:Q", title="Step"),
    tooltip=["step:Q", alt.Tooltip("Real:Q", format=".4f"),
             alt.Tooltip("Imaginary:Q", format=".4f")],
)
st.altair_chart(phase.interactive())
