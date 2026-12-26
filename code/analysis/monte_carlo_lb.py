"""Second, independent estimate of P(public LB > target): anchored on the leaderboard.

The bottom-up model (monte_carlo.py) needs an assumption about how well a GPU-grade model
learns the region-level semantics.  This model avoids it: the best real result known is the
current top of the public leaderboard (0.7517 on 2026-12-04, 44 teams, the top teams used
42-45 submissions), and the plan's score is that value plus the advantages the plan has
over an unknown but strong student pipeline, each with its own uncertainty.

    python code/analysis/monte_carlo_lb.py
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.80)
    ap.add_argument("--n", type=int, default=400_000)
    ap.add_argument("--model-mean", type=float, default=0.015, help="mean advantage in IoU-when-present over the top student")
    ap.add_argument("--model-sd", type=float, default=0.03)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    n = args.n
    tri = rng.triangular
    lb_top = 0.7517                                           # observed
    p = rng.normal(0.736, 0.02, n)                            # measured share of present cells
    # 1. false alarms: metric-aware loss / decoding (measured argmax rates 0.07-0.26, decoded 0.015-0.04)
    fa_student = tri(0.03, 0.10, 0.25, n)
    fa_plan = tri(0.015, 0.035, 0.06, n)
    d_fa = (1 - p) * (fa_student - fa_plan)
    # 2. dust / fog: the plan trains with synthetic haze; the student may or may not have
    student_haze_aug = rng.random(n) < 0.3
    pd_raw, pf_raw = tri(0.03, 0.06, 0.15, n), tri(0.04, 0.09, 0.25, n)
    pd_aug, pf_aug = tri(0.01, 0.03, 0.10, n), tri(0.02, 0.06, 0.18, n)
    u = rng.random(n)
    hyp = rng.multivariate_hypergeometric([800, 100, 100], 800, size=n)
    n_d = np.where(u < 0.5, hyp[:, 1], np.where(u < 0.9, 0, 100))      # random split / private = dust+fog / private = first 200
    n_f = np.where(u < 0.5, hyp[:, 2], np.where(u < 0.9, 0, 100))
    stud = np.where(student_haze_aug, n_d * pd_aug + n_f * pf_aug, n_d * pd_raw + n_f * pf_raw) / 800
    plan = (n_d * pd_aug + n_f * pf_aug) / 800
    d_haze = stud - plan
    # 3. model quality (IoU when present): detail-centred full-resolution design, strong backbone, ensemble  [judgement]
    d_model = p * rng.normal(args.model_mean, args.model_sd, n)
    lb = lb_top + d_fa + d_haze + d_model
    fail = rng.random(n) < 0.08
    lb = np.where(fail, lb - tri(0.01, 0.03, 0.08, n), lb)
    ok = lb > args.target
    q = np.quantile(lb, [0.05, 0.25, 0.5, 0.75, 0.95])
    print("advantage from false-alarm control : mean %+.4f  (5%%..95%% %+.4f..%+.4f)" % (d_fa.mean(), *np.quantile(d_fa, [0.05, 0.95])))
    print("advantage from haze training       : mean %+.4f" % d_haze.mean())
    print("advantage from model quality       : mean %+.4f  sd %.4f   [judgement]" % (d_model.mean(), d_model.std()))
    print("public LB: mean %.4f sd %.4f  quantiles 5/25/50/75/95 = %s" % (lb.mean(), lb.std(), " ".join("%.4f" % x for x in q)))
    print("P(LB > %.2f) = %.4f" % (args.target, ok.mean()))
    for t in (0.7517, 0.77, 0.78):
        print("P(LB > %.4f) = %.4f" % (t, (lb > t).mean()))


if __name__ == "__main__":
    main()
