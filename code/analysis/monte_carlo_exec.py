"""Monte-Carlo estimate of the final public LB score, anchored on measured GPU results.

    LB = V_now + overlap * sum(validation gains still to come) + test-only gains + (validation -> LB gap) + sampling error

Every term is a distribution; measured ones are narrow, assumed ones are wide and marked as such.
Parameters: plan/mc_params_exec.json (edit and rerun as experiments finish).

    python code/analysis/monte_carlo_exec.py
"""
import json
import os

import numpy as np

N = 400_000


def draw(rng, spec):
    kind = spec[0]
    if kind == "normal":
        return rng.normal(spec[1], spec[2], N)
    if kind == "tri":
        return rng.triangular(spec[1], spec[2], spec[3], N)
    if kind == "const":
        return np.full(N, spec[1])
    raise ValueError(kind)


def simulate(params, seed=0, skip=()):
    rng = np.random.default_rng(seed)
    gain_val, gain_lb = np.zeros(N), np.zeros(N)
    for name, spec in params["gains"].items():
        if name in skip:
            continue
        if spec.get("on", "val") == "val":
            gain_val += draw(rng, spec["dist"])
        else:                                   # acts on the test set only (not visible in the validation score)
            gain_lb += draw(rng, spec["dist"])
    # the validation gains overlap (several of them exploit resolution / averaging): they do not add up fully
    v = draw(rng, params["v_now"]) + draw(rng, params["overlap"]) * gain_val
    lb = v + gain_lb + draw(rng, params["gap"]) + rng.normal(0, params["lb_sampling_sd"], N)
    return v, lb


def main():
    params = json.load(open("plan/mc_params_exec.json"))
    os.makedirs("fig", exist_ok=True)
    scenarios = [("all planned steps, without test pseudo-labels", ("pseudo_labels",)), ("all planned steps + test pseudo-labels (needs consent)", ())]
    out = {}
    for label, skip in scenarios:
        v, lb = simulate(params, skip=skip)
        q = np.percentile(lb, [5, 50, 95])
        out[label] = lb
        print(f"{label}")
        print(f"   final validation (fold 4): median {np.median(v):.3f}  5%-95% {np.percentile(v, 5):.3f}-{np.percentile(v, 95):.3f}")
        print(f"   public LB: median {q[1]:.3f}  5%-95% {q[0]:.3f}-{q[2]:.3f}")
        for t in params["thresholds"]:
            print(f"   P(LB > {t}) = {np.mean(lb > t) * 100:.1f}%")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for (label, lb), col in zip(out.items(), ("#4c72b0", "#dd8452")):
            ax.hist(lb, bins=120, range=(0.70, 0.84), density=True, histtype="step", lw=1.6, color=col, label=label)
        for t, name in ((0.8, "target 0.80"), (params["leader"], "current #1")):
            ax.axvline(t, color="k", ls="--", lw=0.8)
            ax.text(t, ax.get_ylim()[1] * 0.95, " " + name, fontsize=8, va="top")
        ax.set_xlabel("public LB mIoU (simulated)")
        ax.set_ylabel("density")
        ax.legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        fig.savefig("fig/mc_exec.png", dpi=150)
        print("figure: fig/mc_exec.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
