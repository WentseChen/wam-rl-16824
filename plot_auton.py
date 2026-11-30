"""Training and result plots of the Auton-cluster runs (results/auton) -> results/auton/plots/*.png.
Run from the repo root: python plot_auton.py   (needs matplotlib)"""
import json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, OUT = "results/auton", "results/auton/plots"
os.makedirs(OUT, exist_ok=True)
TXT, TXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#8c8c8c"  # validated slots 1-3; 7; neutral
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT2, "axes.edgecolor": "#bbbbbb",
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
ev = lambda k: json.load(open(f"{R}/eval_{k}.json"))
tr = lambda k: json.load(open(f"{R}/train_{k}.json"))["iters"]
TRAIN_T, TEST_T = ["handover_mic", "stack_blocks_three"], ["blocks_ranking_size", "handover_block"]


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight"); plt.close(fig); print("wrote", f"{OUT}/{name}.png")


# 1. Final test results: training tasks and test tasks side by side, BC as the reference line
M = [("BC", "bc", GRAY, False), ("GRPO, action head", "grpo_action", BLUE, False), ("GRPO, action head + video", "grpo_both", BLUE, False),
     ("FPO, action head (before fix)", "fpo_action", ORANGE, True), ("FPO, action head", "fpo_fixed_action", ORANGE, False),
     ("FPO, action head + video (before fix)", "fpo_both", ORANGE, True), ("FPO, action head + video", "fpo_fixed_both", ORANGE, False),
     ("ReinFlow, action head (before fix)", "reinflow_action", AQUA, True), ("ReinFlow, action head", "reinflow_fixed_action", AQUA, False),
     ("ReinFlow, action head + video (before fix)", "reinflow_both", AQUA, True), ("ReinFlow, action head + video", "reinflow_fixed_both", AQUA, False),
     ("Video SFT (no RL)", "sft", VIOLET, False), ("Video SFT + GRPO, action head", "sft_rl", VIOLET, False)]
E = {k: ev(k) for _, k, _, _ in M}
fig, axs = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
y = np.arange(len(M))[::-1]
for ax, (title, T) in zip(axs, [("Training tasks (used for RL)", TRAIN_T), ("Test tasks (never used in RL)", TEST_T)]):
    bc = [x for t in T for x in E["bc"][t]["per_seed"]]
    for yi, (name, k, c, old) in zip(y, M):
        v = [x for t in T for x in E[k][t]["per_seed"]]; n = int(sum(v))
        ax.barh(yi, n / len(v) * 100, height=0.62, color=c, alpha=0.45 if old else 1.0, hatch="///" if old else None,
                edgecolor=SURF if not old else c, linewidth=0)
        lab = f"{n}"
        if k != "bc":
            g = sum(int(not a and bool(b)) for a, b in zip(bc, v)); l = sum(int(bool(a) and not b) for a, b in zip(bc, v))
            p = mcnemar(g, l); lab += " *" if p < 0.05 else ""
        ax.text(n / len(v) * 100 + 1, yi, lab, va="center", fontsize=9, color=TXT, bbox=dict(fc=SURF, ec="none", pad=1))
    ax.axvline(sum(bc) / len(bc) * 100, color=TXT, lw=1, ls=(0, (4, 3)))
    ax.text(sum(bc) / len(bc) * 100 + 1, y[0] + 0.75, "BC", fontsize=9, color=TXT)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold"); ax.set_xlim(0, 70); ax.set_xlabel("Success rate (%), 96 episodes")
    ax.grid(axis="y", visible=False)
axs[0].set_yticks(y, [m[0] for m in M])
fig.suptitle("Final evaluation vs. BC (labels: successes out of 96; * p < 0.05, paired McNemar, uncorrected)",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, -0.01, "Hatched = first run before the FPO/ReinFlow fixes. 12 RL iterations each, RTX A6000, Auton cluster.", fontsize=9, color=TXT2)
fig.tight_layout(); save(fig, "final_results")

# 2. Update statistics per iteration: clip fraction, KL, gradient norm (before clipping)
S = [("GRPO", "grpo", BLUE, "-"), ("FPO before fix", "fpo", ORANGE, "--"), ("FPO fixed", "fpo_fixed", ORANGE, "-"),
     ("ReinFlow before fix", "reinflow", AQUA, "--"), ("ReinFlow fixed", "reinflow_fixed", AQUA, "-")]
ROWS = [("Clipped fraction", lambda x: x.get("clip_frac", np.nan), False),
        ("Largest mini-batch KL", lambda x: (x.get("kl") or [np.nan])[-1], True),
        ("Gradient norm (before clip)", lambda x: x.get("grad_norm", np.nan), True)]
fig, axs = plt.subplots(3, 2, figsize=(11, 8.6), sharex=True, layout="constrained")
for j, (col, suf) in enumerate([("RL on the action head", "action"), ("RL on the action head + video", "both")]):
    for i, (rname, f, logy) in enumerate(ROWS):
        ax = axs[i, j]
        for name, k, c, ls in S:
            it = tr(f"{k}_{suf}"); vals = np.array([f(x) for x in it], float)
            vals[~np.isfinite(vals)] = np.nan
            if logy: vals[vals <= 0] = np.nan
            ax.plot([x["it"] for x in it], vals, color=c, ls=ls, lw=2, marker="o", ms=3.5, label=name)
        if logy: ax.set_yscale("log")
        if i == 0: ax.set_title(col, loc="left", fontsize=11, fontweight="bold"); ax.set_ylim(0, 1)
        if j == 0: ax.set_ylabel(rname)
        if i == 2: ax.set_xlabel("RL iteration")
        if i == 1 and j == 0: ax.axhline(0.05, color=TXT2, lw=1, ls=":"); ax.text(11, 0.012, "GRPO's KL stop 0.05", fontsize=8, color=TXT2, ha="right")
fig.legend(*axs[0, 0].get_legend_handles_labels(), ncol=5, loc="upper left", bbox_to_anchor=(0.01, -0.005), fontsize=9)
fig.suptitle("What went wrong: update statistics per iteration (log scale for KL and gradient norm)", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, -0.045, "Before the fixes FPO's and ReinFlow's ratios exploded (gradient norms up to 1e15; ReinFlow clipped 97% of samples).\n"
         "Fixed = per-sample FPO ratio / per-step ReinFlow ratio, dual clip, and video lr 3e-7 for action head + video. "
         "GRPO's KL is per denoising step; FPO's comes from its loss-based ratio.", fontsize=9, color=TXT2, ha="left", va="top")
save(fig, "update_stats")

# 3. Rollout success during training: dominated by which 4 scenes each iteration draws (the same for every run)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (col, suf) in zip(axs, [("RL on the action head", "action"), ("RL on the action head + video", "both")]):
    for name, k, c in [("GRPO", "grpo", BLUE), ("FPO fixed", "fpo_fixed", ORANGE), ("ReinFlow fixed", "reinflow_fixed", AQUA)]:
        it = tr(f"{k}_{suf}")
        ax.plot([x["it"] for x in it], [100 * np.mean(x["success"]) for x in it], color=c, lw=2, marker="o", ms=4, label=name)
    ax.set_title(col, loc="left", fontsize=11, fontweight="bold"); ax.set_xlabel("RL iteration"); ax.set_ylim(0, 100)
axs[0].set_ylabel("Training rollout success (%)"); axs[0].legend(loc="lower left", fontsize=9)
fig.suptitle("Training rollout success per iteration (32 rollouts on 4 scenes)", x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.02)
fig.text(0.01, -0.06, "Every run draws the same 4 scenes per iteration, so the curves rise and fall together: "
         "the scene, not learning, sets each point. ReinFlow uses its own exploration noise, hence different values.", fontsize=9, color=TXT2)
fig.tight_layout(); save(fig, "rollout_success")

# 4. Video SFT: SFT loss and rollout success
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for name, k, c in [("Video SFT", "sft", BLUE), ("Video SFT + GRPO, action head", "sft_rl", ORANGE)]:
    it = tr(k)
    axs[0].plot([x["it"] for x in it], [x.get("sft_loss", np.nan) for x in it], color=c, lw=2, marker="o", ms=4, label=name)
    axs[1].plot([x["it"] for x in it], [100 * np.mean(x["success"]) for x in it], color=c, lw=2, marker="o", ms=4, label=name)
it = tr("grpo_action")
axs[1].plot([x["it"] for x in it], [100 * np.mean(x["success"]) for x in it], color=GRAY, lw=1.5, ls="--", marker="o", ms=3, label="GRPO, action head (reference)")
axs[0].set_title("Video flow-matching loss (mean per iteration)", loc="left", fontsize=11, fontweight="bold"); axs[0].set_ylabel("SFT loss")
axs[1].set_title("Training rollout success", loc="left", fontsize=11, fontweight="bold"); axs[1].set_ylabel("%"); axs[1].set_ylim(0, 100)
for ax in axs: ax.set_xlabel("Iteration")
axs[0].legend(loc="upper right", fontsize=9); axs[1].annotate("GRPO, action head\n(reference, same scenes)", (it[-1]["it"], 100 * np.mean(it[-1]["success"])), xytext=(-4, 22),
                textcoords="offset points", ha="right", fontsize=8.5, color=TXT2)
fig.suptitle("Video SFT (lr 1e-5): the video loss falls, but the policy's rollouts get worse", x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.02)
fig.text(0.01, -0.06, "Rollouts on the same scenes as the GRPO run. Iterations with 0% have every rollout failing (no RL signal; SFT still trains).",
         fontsize=9, color=TXT2)
fig.tight_layout(); save(fig, "video_sft")
