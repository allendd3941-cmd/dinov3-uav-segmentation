"""Monte-Carlo estimate of P(public leaderboard mIoU > target) for a given plan.

Every source of error is an explicit distribution in a JSON parameter file, so the
estimate can be revised whenever new evidence (a CPU probe, a leaderboard
calibration) comes in.  Run:

    python code/analysis/monte_carlo.py --params plan/mc_params.json --fig fig/mc_plan.png

Model of the public-leaderboard score L
---------------------------------------
The competition metric is a mean over (image, class) cells.  With
  p   = share of cells whose class is present in the ground truth   (measured: 0.736 on all training images;
        0.689 on the validation split, so every anchor is re-weighted to the training-set composition)
  X   = mean IoU of the present cells (a miss counts as 0)
  FA  = share of absent cells that receive a false alarm (score 0 instead of 1)
the in-domain validation score is      V = (1 - p) * (1 - FA) + p * X.

  X  = X_L + psi * (X_U - X_L) - c_sem + d_ens
       X_L  : measured, perfect region-level semantics + small detail network trained 2.4 epochs (lower anchor)
       X_U  : measured, perfect sub-cell class fractions + small detail network (upper anchor) + uplift
       psi  : share of that detail gap closed by the full-resolution GPU pipeline   [assumption]
       c_sem: loss from imperfect semantics of a real model                         [assumption]
       d_ens: gain from ensembling / test-time augmentation                         [literature]
  FA : false-alarm rate after metric-aware decoding (measured before/after on a CPU probe)
  seen-weather test images : S_seen = V + shift
  dust / fog test images   : S_seen - P_dust,  S_seen - P_fog  (measured on synthetic haze, widened)
  public split scenario    : which of the 1000 test images form the public 800
  metric scenario          : host metric = per-image mIoU (as re-implemented) or dataset-level mIoU
  execution                : probability that the pipeline is not completed as planned
"""
import argparse
import json

import numpy as np


def tri(rng, lo, mode, hi, n):
    return rng.triangular(lo, mode, hi, n) if hi > lo else np.full(n, mode)


def draw(rng, spec, n):
    kind = spec["dist"]
    if kind == "tri":
        return tri(rng, spec["lo"], spec["mode"], spec["hi"], n)
    if kind == "normal":
        return rng.normal(spec["mean"], spec["sd"], n)
    if kind == "beta":
        return rng.beta(spec["a"], spec["b"], n)
    if kind == "uniform":
        return rng.uniform(spec["lo"], spec["hi"], n)
    if kind == "const":
        return np.full(n, spec["value"])
    raise ValueError(kind)


def simulate(p, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    x_l, x_u = draw(rng, p["X_L"], n), draw(rng, p["X_U"], n)
    psi = draw(rng, p["psi"], n)
    x = x_l + psi * np.maximum(x_u - x_l, 0) - draw(rng, p["c_sem"], n) + draw(rng, p["d_ens"], n)
    fa = draw(rng, p["FA"], n)
    pp = draw(rng, p["p_present"], n)
    v = (1 - pp) * (1 - fa) + pp * x
    s_seen = v + draw(rng, p["shift_seen"], n)
    p_dust, p_fog = draw(rng, p["P_dust"], n), draw(rng, p["P_fog"], n)

    # public split scenario: counts of (seen, dust, fog) images inside the public 800
    sc = p["split"]
    u = rng.random(n)
    n_dust = np.empty(n)
    n_fog = np.empty(n)
    is_rand = u < sc["random"]
    is_tail = (u >= sc["random"]) & (u < sc["random"] + sc["tail_private"])
    is_head = ~is_rand & ~is_tail
    # random exact 800/200: multivariate hypergeometric over (800 seen, 100 dust, 100 fog)
    hyp = rng.multivariate_hypergeometric([800, 100, 100], 800, size=n)
    n_dust[is_rand], n_fog[is_rand] = hyp[is_rand, 1], hyp[is_rand, 2]
    n_dust[is_tail], n_fog[is_tail] = 0, 0            # private = the 200 dust/fog images
    n_dust[is_head], n_fog[is_head] = 100, 100        # private = first 200 (all seen weather)
    lb = s_seen - (n_dust * p_dust + n_fog * p_fog) / 800.0
    # finite public sample: image-to-image score spread / sqrt(800)
    lb = lb + rng.normal(0, p["public_sampling_sd"], n)

    # metric scenario: if the host uses dataset-level mIoU the same predictions score higher
    alt = rng.random(n) >= p["metric"]["p_per_image"]
    lb = lb + alt * draw(rng, p["metric"]["alt_uplift"], n)

    # execution risk: pipeline not finished -> fall back to a weaker result
    fail = rng.random(n) < p["execution"]["p_fail"]
    lb = np.where(fail, lb - draw(rng, p["execution"]["fail_drop"], n), lb)
    return {"lb": lb, "v": v, "is_rand": is_rand, "is_tail": is_tail, "alt": alt, "fail": fail,
            "psi": psi, "p_fog": p_fog, "p_dust": p_dust, "x": x, "fa": fa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="plan/mc_params.json")
    ap.add_argument("--target", type=float, default=0.80)
    ap.add_argument("--n", type=int, default=400_000)
    ap.add_argument("--fig", default="")
    args = ap.parse_args()
    p = json.load(open(args.params))
    s = simulate(p, args.n)
    lb = s["lb"]
    ok = lb > args.target
    q = np.quantile(lb, [0.05, 0.25, 0.5, 0.75, 0.95])
    print(f"params: {args.params}   n = {args.n}")
    print(f"IoU when present X : mean {s['x'].mean():.4f}  5%..95% {np.quantile(s['x'], 0.05):.4f}..{np.quantile(s['x'], 0.95):.4f}")
    print(f"in-domain V        : mean {s['v'].mean():.4f}  5%..95% {np.quantile(s['v'], 0.05):.4f}..{np.quantile(s['v'], 0.95):.4f}")
    print(f"public LB          : mean {lb.mean():.4f}  sd {lb.std():.4f}  quantiles 5/25/50/75/95 = " + " ".join(f"{x:.4f}" for x in q))
    print(f"P(LB > {args.target}) = {ok.mean():.4f}   (Monte-Carlo s.e. {np.sqrt(ok.mean() * (1 - ok.mean()) / args.n):.4f})")
    print("conditional on scenario:")
    for name, m in (("random public split", s["is_rand"]), ("private = dust+fog", s["is_tail"]),
                    ("private = first 200", ~s["is_rand"] & ~s["is_tail"]),
                    ("metric = per-image", ~s["alt"]), ("metric = dataset-level", s["alt"])):
        if m.any():
            print(f"   {name:24s} weight {m.mean():.2f}   P = {ok[m].mean():.4f}")
    for t in (0.70, 0.75, 0.78):
        print(f"P(LB > {t:.2f}) = {(lb > t).mean():.4f}")
    print("P(LB > target) by share of the detail gap closed (psi):")
    edges = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
    for a, b in zip(edges[:-1], edges[1:]):
        m = (s["psi"] >= a) & (s["psi"] < b)
        if m.sum() > 500:
            print(f"   psi {a:.1f}-{b:.1f}: prior weight {m.mean():.2f}   P = {ok[m].mean():.3f}")
    print("P(LB > target) by final in-domain validation score V (what the gates measure):")
    for a in np.arange(0.76, 0.90, 0.02):
        m = (s["v"] >= a) & (s["v"] < a + 0.02)
        if m.sum() > 500:
            print(f"   V {a:.2f}-{a + 0.02:.2f}: weight {m.mean():.2f}   P = {ok[m].mean():.3f}")
    # one-at-a-time sensitivity: correlation of each uncertain input with the outcome
    print("rank correlation of inputs with LB:")
    for k in ("psi", "x", "fa", "p_fog", "p_dust"):
        a, b = np.argsort(np.argsort(s[k])), np.argsort(np.argsort(lb))
        print(f"   {k:8s} {np.corrcoef(a, b)[0, 1]:+.2f}")
    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.hist(lb, bins=120, color="#4477aa", alpha=0.85, density=True)
        ax.axvline(args.target, color="#cc3311", lw=2)
        ax.set_xlabel("simulated public leaderboard mIoU")
        ax.set_ylabel("density")
        ax.set_title(f"P(LB > {args.target}) = {ok.mean():.1%}")
        fig.tight_layout()
        fig.savefig(args.fig, dpi=130)
        print("saved", args.fig)


if __name__ == "__main__":
    main()
