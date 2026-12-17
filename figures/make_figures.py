#!/usr/bin/env python3
#!/usr/bin/env python3
"""
Every figure in the report and presentation, made from the simulated data and results/ (run experiments.evaluate first).

  python -m figures.make_figures        (from the code_and_data folder)

Writes results/figures/*.png and results/figures/chart_data.json (the numbers behind each chart).
"""
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import hilbert

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from simulator.params import P  # noqa: E402

BLUE, ORANGE, GRAY, INK = "#2A78D6", "#EB6834", "#A3A29C", "#4A5560"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E4E3DF"})
os.chdir(Path(__file__).resolve().parents[1])
os.makedirs("results/figures", exist_ok=True)
R = json.load(open("results/final_results.json"))
pred = pd.read_csv("results/final_predictions.csv")
meta = pd.read_csv("data/main/episodes.csv")
phan = pd.read_csv("data/main/phantoms.csv")
d = np.load("data/main/dataset.npz")
X1 = pd.read_csv("results/final_features_task1.csv")
CD = {}

# ---- slide 3: fat thickness of each phantom vs BMI (Sebro 2022 regression + casting error) -------------
CD["fat_vs_bmi"] = {s: dict(x=phan.bmi[phan.sex == s].round(2).tolist(),
                            y=phan.fat_as_cast_mm[phan.sex == s].round(2).tolist()) for s in ("M", "F")}

# ---- slide 4: one insertion. Pick a clean, typical episode: echo found, boundary near 17 mm -------------
ok = meta.us_detected.astype(bool) & (meta.us_scans == 1) & meta.skin_punctured.astype(bool)
ep = int((meta.boundary_true_mm[ok] - 17.0).abs().idxmin())
C, FS = P["planner.c_assumed_m_s"], P["us.fs_Hz"]
t = np.arange(d["us_rf"].shape[1]) / FS
env = np.abs(hilbert(d["us_rf"][ep].astype(float)))
t_surf = (meta.gap_est_mm[ep] - P["cad.probe_ahead_of_tip_mm"]) * 2e-3 / P["standoff.c_m_s"]
depth = (t - t_surf) * C / 2 * 1e3
grid = np.round(np.arange(-2.0, 30.0, 0.2), 1)
a = np.interp(grid, depth, env)
a = a / a.max()
truth = np.zeros_like(grid)
truth[np.argmin(np.abs(grid - meta.boundary_true_mm[ep]))] = 1.0
n = d["n_samples"][ep]
s, f = d["stage_mm"][ep, :n].astype(float), d["force_N"][ep, :n].astype(float)
stop = int(np.argmax(s)) + 1
sg = np.round(np.arange(0, np.floor(s[stop - 1] * 4) / 4 + 0.01, 0.25), 2)
CD["one_insertion"] = dict(episode=ep, phantom=meta.phantom[ep], boundary_true_mm=float(meta.boundary_true_mm[ep]),
                           aline=dict(depth_mm=grid.tolist(), echo=np.round(a, 4).tolist(), truth=truth.tolist()),
                           force=dict(travel_mm=sg.tolist(), force_N=np.round(np.interp(sg, s[:stop], f[:stop]), 4).tolist()))

# ---- slide 6: linear fit on the echo estimate (Task 1) -----------------------------------------------------
fit = R["linear_echo_fit"]
fig, ax = plt.subplots(figsize=(6.2, 4.45), dpi=200)
found = meta.us_detected.astype(bool)
ax.scatter(X1.rule_est_mm[found], meta.boundary_true_mm[found], s=10, color=BLUE, alpha=0.5, lw=0, label="Insertions (echo found)")
ax.scatter(X1.rule_est_mm[~found], meta.boundary_true_mm[~found], s=26, color=GRAY, marker="x", label="Echo missed (rule uses 14 mm)")
xx = np.array([4, 36])
ax.plot(xx, xx, color=INK, ls="--", lw=1.4, label="Rule: true = estimate")
ax.plot(xx, fit["slope"] * xx + fit["intercept"], color=ORANGE, lw=2.4,
        label=f"Fitted: true = {fit['slope']:.2f} x est + {fit['intercept']:.1f}")
ax.set(xlabel="Echo-peak estimate (mm)", ylabel="True boundary depth (mm)", xlim=(4, 36), ylim=(4, 36))
ax.legend(loc="upper left", fontsize=10.5, frameon=False)
fig.tight_layout()
fig.savefig("results/figures/linear_fit.png")
plt.close(fig)

# ---- slide 9: results ----------------------------------------------------------------------------------
t1, t2 = R["task1"], R["task2"]
CD["task1_mae"] = {"Random forest": t1["forest"]["MAE"], "Linear (all 13 features)": t1["linear_all"]["MAE"],
                   "Linear (echo only)": t1["linear_echo"]["MAE"], "Echo-peak rule": t1["rule"]["MAE"]}
CD["task2_within1"] = {"As designed": t2["as_designed"]["within_1"] * 100, "Constant offset": t2["offset"]["within_1"] * 100,
                       "Linear (ridge)": t2["linear"]["within_1"] * 100, "Random forest": t2["forest"]["within_1"] * 100}

# ---- slide 10: error analysis ----------------------------------------------------------------------------
res = pred.t1_forest - pred.boundary_true_mm
fd = pred.us_detected.astype(bool)
fig, ax = plt.subplots(figsize=(6.0, 4.1), dpi=200)
ax.axhspan(-0.5, 0.5, color="#E4E3DF", alpha=0.8, lw=0)
ax.scatter(pred.fat_true_mm[fd], res[fd], s=10, color=BLUE, alpha=0.5, lw=0, label="Echo found")
ax.scatter(pred.fat_true_mm[~fd], res[~fd], s=40, color=ORANGE, marker="x", lw=2, label="Echo missed")
ax.text(pred.fat_true_mm.max(), 0.62, "±0.5 mm", ha="right", color=INK, fontsize=11)
ax.set(xlabel="True fat thickness (mm)", ylabel="Forest error (mm)\n+ = predicts too deep")
lim = np.ceil(np.abs(res).max())
ax.set_ylim(-lim, lim)
ax.legend(loc="lower left", frameon=False)
fig.tight_layout()
fig.savefig("results/figures/residual_vs_fat.png")
plt.close(fig)
ea = R["error_analysis"]
# split the found echoes: rule within 3 mm of the truth ("right peak") vs off by more ("wrong peak")
e_rule = (pred.t1_rule - pred.boundary_true_mm).abs()
e_for = (pred.t1_forest - pred.boundary_true_mm).abs()
grp = np.where(~fd, "Echo missed", np.where(e_rule > 3.0, "Wrong peak", "Right peak"))
CD["error_breakdown"] = {g: dict(n=int((grp == g).sum()), share_rows=float((grp == g).mean()),
                                 rule_mae=float(e_rule[grp == g].mean()), forest_mae=float(e_for[grp == g].mean()),
                                 share_forest_error=float(e_for[grp == g].sum() / e_for.sum()))
                         for g in ("Right peak", "Wrong peak", "Echo missed")}

# ---- slide 11: robustness -------------------------------------------------------------------------------
CD["learning_curve"] = R["learning_curve_t1"]
CD["noise"] = R["noise_sweep"]

# ---- slide 7: the depth-2 tree drawn on the slide (same fit as final_model.py), with leaf sizes ------------
from sklearn.tree import DecisionTreeRegressor  # noqa: E402
X2 = pd.read_csv("results/final_features_task2.csv").drop(columns="phantom")
tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(X2.fillna(X2.median()), meta.placement_error_mm)
tr = tree.tree_
CD["tree"] = [dict(node=i, feature=(X2.columns[tr.feature[i]] if tr.feature[i] >= 0 else None),
                   threshold=float(tr.threshold[i]), value_mm=float(tr.value[i][0][0]), n=int(tr.n_node_samples[i]))
              for i in range(tr.node_count)]


# ---- slide 3: the two labels the models predict ---------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.25), dpi=200)
axs[0].hist(meta.boundary_true_mm, bins=24, color=BLUE, edgecolor="white")
axs[0].set(xlabel="True boundary depth (mm)", ylabel="Insertions", title="Task 1 label")
axs[1].hist(meta.placement_error_mm.clip(-8, 2), bins=np.arange(-8, 2.01, 0.4), color=ORANGE, edgecolor="white")
axs[1].set(xlabel="True placement error (mm)", title="Task 2 label (− = stopped short)")
for ax in axs:
    ax.title.set_fontsize(12)
    ax.title.set_color(INK)
fig.tight_layout()
fig.savefig("results/figures/label_histograms.png")
plt.close(fig)

# ---- PNG versions of the remaining charts --------------------------------------------------------------
def save(fig, name):
    """Save a figure to results/figures/<name>.png and close it."""
    fig.tight_layout()
    fig.savefig(f"results/figures/{name}.png")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(6, 4), dpi=200)            # simulated people: fat thickness vs BMI
for k, lab, col in (("M", "Male", BLUE), ("F", "Female", ORANGE)):
    ax.scatter(CD["fat_vs_bmi"][k]["x"], CD["fat_vs_bmi"][k]["y"], color=col, s=22, label=lab)
ax.set(xlabel="BMI", ylabel="Fat thickness (mm)", title="Fat thickness of each simulated person")
ax.legend(frameon=False)
save(fig, "fat_vs_bmi")

oi = CD["one_insertion"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), dpi=200)  # one example insertion
axs[0].plot(oi["aline"]["depth_mm"], oi["aline"]["echo"], color=BLUE, lw=1.2)
axs[0].axvline(oi["boundary_true_mm"], color=ORANGE, lw=2, label="True boundary")
axs[0].set(xlabel="Depth below skin (mm)", ylabel="Echo strength (normalized)", title="Ultrasound A-line")
axs[0].legend(frameon=False)
axs[1].plot(oi["force"]["travel_mm"], oi["force"]["force_N"], color=BLUE, lw=1.5)
axs[1].set(xlabel="Needle travel (mm)", ylabel="Force (N)", title="Force trace")
save(fig, "one_insertion")

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), dpi=200)  # results, both tasks
k1, v1 = list(CD["task1_mae"].keys())[::-1], list(CD["task1_mae"].values())[::-1]
axs[0].barh(k1, v1, color=[GRAY if "rule" in k else BLUE for k in k1])      # baselines gray, models blue
axs[0].set(xlabel="MAE (mm), unseen phantoms", title="Task 1: boundary depth")
for i, v in enumerate(v1):
    axs[0].text(v + 0.02, i, f"{v:.2f}", va="center")
k2, v2 = list(CD["task2_within1"].keys()), list(CD["task2_within1"].values())
axs[1].bar([k.replace(' ', '\n', 1) for k in k2], v2, color=[GRAY, GRAY, BLUE, BLUE])
axs[1].set(ylabel="% within ±1 mm", title="Task 2: after correction", ylim=(0, 105))
for i, v in enumerate(v2):
    axs[1].text(i, v + 1.5, f"{v:.0f}", ha="center")
save(fig, "results_both_tasks")

fig, ax = plt.subplots(figsize=(6, 4), dpi=200)            # where the Task 1 error comes from
g = list(CD["error_breakdown"].keys())
xg = np.arange(len(g))
ax.bar(xg - 0.2, [CD["error_breakdown"][k]["rule_mae"] for k in g], 0.4, color=GRAY, label="Echo-peak rule")
ax.bar(xg + 0.2, [CD["error_breakdown"][k]["forest_mae"] for k in g], 0.4, color=BLUE, label="Random forest")
ax.set_xticks(xg, [f"{k}\n(n={CD['error_breakdown'][k]['n']})" for k in g])
ax.set(ylabel="Task 1 MAE (mm)", title="Error by ultrasound outcome")
ax.legend(frameon=False)
save(fig, "error_breakdown")

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), dpi=200)  # robustness
n = list(CD["learning_curve"].keys())
for k, lab, col in (("forest", "Random forest", BLUE), ("linear", "Linear (ridge)", ORANGE), ("rule", "Echo-peak rule", GRAY)):
    axs[0].plot(n, [CD["learning_curve"][m][k] for m in n], "o-", color=col, label=lab)
axs[0].set(xlabel="Training phantoms", ylabel="Task 1 MAE (mm)", title="Learning curve")
axs[0].legend(frameon=False)
lv = list(CD["noise"].keys())
for k, lab, col in (("t1_forest", "Task 1 forest", BLUE), ("t2_forest", "Task 2 forest", ORANGE), ("t1_rule", "Task 1 rule", GRAY)):
    axs[1].plot([f"{x}x" for x in lv], [CD["noise"][m][k] for m in lv], "o-", color=col, label=lab)
axs[1].set(xlabel="Simulated noise (x nominal)", ylabel="MAE (mm), 20 new phantoms", title="Noise test")
axs[1].legend(frameon=False)
save(fig, "robustness")

# ---- Teaching Track: random forests (from results/teaching_results.json) -------------------------------
T = json.load(open("results/teaching_results.json"))
toy = T["toy"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), dpi=200, sharey=True)     # 1-D worked example
for ax in axs:
    ax.scatter(toy["x"], toy["y"], s=18, color=INK, zorder=3, label="Training data")
    ax.plot(toy["grid"], np.sin(toy["grid"]), color=GRAY, lw=2, ls="--", label="True function")
axs[0].plot(toy["grid"], toy["tree"], color=ORANGE, lw=2, label="One deep tree")
axs[0].set_title(f"One deep tree: follows the noise (MSE vs truth {toy['tree_MSE_vs_truth']:.3f})", fontsize=12)
for tr in toy["three_trees"]:
    axs[1].plot(toy["grid"], tr, color=BLUE, lw=0.8, alpha=0.35)
axs[1].plot([], [], color=BLUE, lw=0.8, alpha=0.5, label="3 of the bootstrapped trees")
axs[1].plot(toy["grid"], toy["forest"], color=BLUE, lw=2.5, label="Forest = average of 100")
axs[1].set_title(f"Average of 100 bootstrapped trees (MSE vs truth {toy['forest_MSE_vs_truth']:.3f})", fontsize=12)
for ax in axs:
    ax.set_xlabel("x")
    ax.legend(fontsize=10, frameon=False, loc="lower left")
axs[0].set_ylabel("y")
save(fig, "teaching_intuition")

fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), dpi=200)                  # error vs number of trees
for ax, name in zip(axs, ("insertions", "diabetes")):
    r = T[name]
    n = np.arange(1, len(r["trees_curve_MAE"]["ours"]) + 1)
    ax.plot(n, r["trees_curve_MAE"]["ours"], color=BLUE, lw=2.2, label="Our implementation")
    ax.plot(n, r["trees_curve_MAE"]["sklearn"], color=ORANGE, lw=2, ls="--", label="scikit-learn")
    ax.axhline(r["tree"]["MAE"], color=GRAY, lw=1.6, ls=":", label="One decision tree")
    ax.axhline(r["linear"]["MAE"], color=INK, lw=1.6, ls="-.", label="Linear regression")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    ax.set(xlabel="Number of trees", ylabel=f"Test MAE, {r['unit']}", title=f"{name.capitalize()} (n = {r['n']})")
    ax.legend(fontsize=10, frameon=False)
save(fig, "teaching_trees")

json.dump(CD, open("results/figures/chart_data.json", "w"), indent=1)
print("example episode:", ep, meta.phantom[ep], f"boundary {meta.boundary_true_mm[ep]:.1f} mm")
print("wrote results/figures/*.png and results/figures/chart_data.json")
