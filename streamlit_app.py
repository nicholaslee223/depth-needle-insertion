"""
DEPTH web demo (Streamlit): simulate one needle insertion for a person you describe, then compare the simple
ultrasound rule, our trained random forests and the simulator's true answer.

  streamlit run streamlit_app.py

Uses simulator/ (physics simulator), features/ (the same features as the project) and demo_model/ (two random
forests trained on all 900 simulated insertions by train_demo_model.py).
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "simulator"))     # the simulator imports its parameters as a sibling module
import params as simparams                        # noqa: E402
import simulate_insertions as sim                 # noqa: E402
from features.features import force_features, us_features   # noqa: E402

BASE = dict(simparams.P)                          # nominal parameters, restored before every run
NOISE = {"0.5x (quieter)": "0.5", "1x (normal)": "1", "2x (noisier)": "2", "4x (very noisy)": "4"}
C_ASSUMED, FS = simparams.P["planner.c_assumed_m_s"], simparams.P["us.fs_Hz"]


@st.cache_resource
def load_models():
    """Load the two trained forests and the training medians once per server."""
    info = json.load(open(ROOT / "demo_model/model_info.json"))
    return (joblib.load(ROOT / "demo_model/forest_task1.joblib"), joblib.load(ROOT / "demo_model/forest_task2.joblib"),
            info, pd.Series(info["medians_task1"]), pd.Series(info["medians_task2"]))


def simulate(sex, bmi, age, site, noise, seed):
    """Run the simulator for one insertion. Returns the episode summary, the A-line and the force trace."""
    simparams.P.clear()
    simparams.P.update(BASE)
    simparams.P.update(json.load(open(ROOT / f"simulator/configs/noise_{NOISE[noise]}.json")))
    try:
        rng = np.random.default_rng(int(seed))
        hw = sim.make_hardware(np.random.default_rng(1))      # the same build as the training data
        s = "M" if sex == "Male" else "F"
        fat = max(3.0, simparams.sebro_fat_mm(s, bmi, age))   # Sebro 2022 regression on 386 patients
        spec = dict(id="you", sex=s, body_type=simparams.bmi_class(bmi), bmi=round(bmi, 1), age=round(age),
                    fat_nominal_mm=round(fat, 2), basis="demo")
        ph = sim.make_phantom(spec, rng)
        needle = sim.new_needle(0, rng)
        grid = sim.site_grid()
        return sim.run_episode(0, ph, int(site), grid[int(site)], needle, hw, rng)
    finally:
        simparams.P.clear()
        simparams.P.update(BASE)


def features(meta, rf, ins, info, med1, med2):
    """Build the Task 1 and Task 2 feature rows exactly as in training, filling gaps with training medians."""
    m = pd.DataFrame([meta])
    d = dict(us_rf=rf[None, :], n_samples=np.array([len(ins["t"])]),
             stage_mm=np.asarray(ins["stage_mm"])[None, :], force_N=np.asarray(ins["force_N"])[None, :])
    U, F = us_features(m, d), force_features(m, d)
    X2 = pd.concat([U[["rule_est_mm", "snr", "missed"]], F, U[["gap_est_mm"]]], axis=1)
    return U[info["features_task1"]].fillna(med1), X2[info["features_task2"]].fillna(med2)


def plot_aline(meta, rf, rule, forest, true):
    """Ultrasound echo strength vs depth below the skin, with the three depth answers marked."""
    t = np.arange(len(rf)) / FS
    env = np.abs(hilbert(rf.astype(float)))
    t_surf = (meta["gap_est_mm"] - simparams.P["cad.probe_ahead_of_tip_mm"]) * 2e-3 / simparams.P["standoff.c_m_s"]
    depth = (t - t_surf) * C_ASSUMED / 2 * 1e3
    keep = (depth > -2) & (depth < 40)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.semilogy(depth[keep], env[keep] + 1e-4, color="#4a90c8", lw=0.8)
    ax.axvline(true, color="#2e8b57", lw=2, label=f"true boundary {true:.1f} mm")
    ax.axvline(rule, color="#eb6834", lw=1.6, ls="--", label=f"simple rule {rule:.1f} mm")
    ax.axvline(forest, color="#16202a", lw=1.6, ls=":", label=f"random forest {forest:.1f} mm")
    ax.set_xlabel("depth below the skin (mm, assuming 1540 m/s)")
    ax.set_ylabel("echo strength")
    ax.set_title("Ultrasound A-line")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.95)
    fig.tight_layout()
    return fig


def plot_force(ins):
    """Load cell force vs how far the stage has moved, for the forward stroke."""
    s, f = np.asarray(ins["stage_mm"]), np.asarray(ins["force_N"])
    stop = int(np.argmax(s)) + 1
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(s[:stop], f[:stop], color="#4a90c8", lw=1)
    ax.set_xlabel("stage travel (mm)")
    ax.set_ylabel("force (N)")
    ax.set_title("Needle force as the needle goes in")
    fig.tight_layout()
    return fig


def randomize():
    """Random inputs in the same ranges as the training data."""
    r = np.random.default_rng()
    st.session_state.update(sex=str(r.choice(["Male", "Female"])), bmi=round(float(r.uniform(18.5, 40)), 1),
                            age=int(r.uniform(20, 65)), site=int(r.integers(0, 15)), seed=int(r.integers(0, 10_000)))


st.set_page_config(page_title="DEPTH: needle insertion demo", layout="wide")
st.title("DEPTH: predicting needle depth from ultrasound and force")
st.markdown(
    "Describe a person in the sidebar. The app simulates one needle insertion into a matching layered skin, fat and "
    "muscle phantom, then compares three answers for where the muscle starts: the simple ultrasound rule, our random "
    "forest, and the simulator's true value. It also predicts how far the needle tip will land from its target.  \n"
    "*Team CTRL, CMSI 5350 (Machine Learning), LMU. All data is simulated. This is a course project and not a "
    "medical device.*")

with st.sidebar:
    st.header("Person and insertion")
    sex = st.radio("Sex", ["Male", "Female"], index=1, key="sex", horizontal=True)
    bmi = st.slider("BMI", 18.5, 40.0, 32.0, 0.1, key="bmi")
    age = st.slider("Age", 20, 65, 40, key="age")
    site = st.slider("Insertion site on the phantom (7 = centre)", 0, 14, 7, key="site")
    noise = st.selectbox("Sensor noise", list(NOISE), index=1, key="noise")
    seed = st.number_input("Random seed (change it for a new insertion)", 0, 10_000, 1, key="seed")
    st.button("Random person", on_click=randomize)

F1, F2, INFO, MED1, MED2 = load_models()
meta, rf, ins = simulate(sex, bmi, age, site, noise, seed)
X1, X2 = features(meta, rf, ins, INFO, MED1, MED2)
true = float(meta["boundary_true_mm"])
rule = float(X1.rule_est_mm.iloc[0])
forest = float(F1.predict(X1)[0])
err = float(meta["placement_error_mm"])
pred_err = float(F2.predict(X2)[0])

echo = "found" if meta["us_detected"] else "**not found**, so the rule fell back to 14 mm"
st.markdown(f"**This person:** {sex}, BMI {bmi:.1f} ({simparams.bmi_class(bmi).replace('_', ' class ')}), "
            f"age {age}. Simulated fat layer **{meta['fat_true_mm']:.1f} mm**. Ultrasound echo {echo}.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Task 1: how deep is the fat-muscle boundary?")
    st.table(pd.DataFrame({"Depth (mm)": [f"{true:.2f}", f"{rule:.2f}", f"{forest:.2f}"],
                           "Off by (mm)": ["", f"{abs(rule - true):.2f}", f"{abs(forest - true):.2f}"]},
                          index=["True (from the simulator)", "Simple ultrasound rule", "Our random forest"]))
    st.pyplot(plot_aline(meta, rf, rule, forest, true))
with c2:
    st.subheader("Task 2: how far will the tip land from its target?")
    st.table(pd.DataFrame({"mm": [f"{err:+.2f}", f"{pred_err:+.2f}", f"{err - pred_err:+.2f}"]},
                          index=["Actual placement error, as designed", "Our random forest's predicted error",
                                 "Error left after correcting by the prediction"]))
    st.caption("Negative means the tip stopped short of the target.")
    st.pyplot(plot_force(ins))

st.markdown(
    f"**About the model.** Two random forests ({INFO['trained_on']}) trained on features from the ultrasound A-line "
    "(Task 1) and from ultrasound, needle force and needle travel (Task 2). On people the models never saw, the "
    "forest cut the boundary error from 1.26 mm with the simple rule to 0.59 mm and put 91% of insertions within "
    "1 mm of the target. It learned at normal noise, so expect it to do worse at other noise levels.")
