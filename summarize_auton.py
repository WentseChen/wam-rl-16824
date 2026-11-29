"""Auton-cluster runs vs this cluster's BC: training and test tasks separately, paired McNemar exact, training stats.
Run from the repo root: python summarize_auton.py"""
import json, math
R = "results/auton"
GROUPS = [("Training tasks", ["handover_mic", "stack_blocks_three"]), ("Test tasks", ["blocks_ranking_size", "handover_block"])]
M = [("BC", "bc"), ("GRPO, action head", "grpo_action"), ("GRPO, action head + video", "grpo_both"),
     ("FPO, action head", "fpo_action"), ("FPO, action head + video", "fpo_both"),
     ("FPO fixed, action head", "fpo_fixed_action"), ("FPO fixed, action head + video", "fpo_fixed_both"),
     ("ReinFlow, action head", "reinflow_action"), ("ReinFlow, action head + video", "reinflow_both"),
     ("ReinFlow fixed, action head", "reinflow_fixed_action"), ("ReinFlow fixed, action head + video", "reinflow_fixed_both"),
     ("Video SFT", "sft"), ("Video SFT + RL", "sft_rl")]
E = {name: json.load(open(f"{R}/eval_{k}.json")) for name, k in M}


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


for g, T in GROUPS:
    print(f"\n## {g}\n| Method | " + " | ".join(T) + " | Total / 96 | p vs BC (+gained/-lost) |\n|---|" + "---|" * (len(T) + 2))
    for name, r in E.items():
        tot = int(sum(sum(r[t]["per_seed"]) for t in T)); p = ""
        if name != "BC":
            pr = [(x, y) for t in T for x, y in zip(E["BC"][t]["per_seed"], r[t]["per_seed"])]
            gg, ll = sum(int(not x and bool(y)) for x, y in pr), sum(int(bool(x) and not y) for x, y in pr)
            p = f"{mcnemar(gg, ll):.3f} (+{gg}/-{ll})"
        print(f"| {name} | " + " | ".join(str(int(sum(r[t]["per_seed"]))) for t in T) + f" | {tot} | {p} |")
print("\n| Training | iterations | optimizer steps | KL stops | skipped | mean clip fraction |\n|---|---|---|---|---|---|")
for name, k in M[1:]:
    it = json.load(open(f"{R}/train_{k}.json"))["iters"]
    print(f"| {name} | {len(it)} | {sum(x.get('n_step', 0) for x in it)} | {sum('kl_stop' in x for x in it)} | "
          f"{sum(bool(x.get('skipped')) for x in it)} | {sum(x.get('clip_frac', 0) for x in it) / len(it):.3f} |")
