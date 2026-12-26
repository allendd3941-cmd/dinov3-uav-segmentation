"""Freeze everything behind one Kaggle submission so that it can be reproduced later.

For a submission built by `code/infer.py --csv submissions/<name>.csv` (which writes docs/submissions/<name>.json):

  releases/<name>/
    submission.csv           the exact file that was uploaded (SHA-256 checked against the manifest)
    manifest.json            models, training arguments, TTA, post-processing, command, commit + the scores
    source_<commit>.zip      `git archive` of the repository at the commit that built the file
    weights/                 copies of the checkpoints and of the min-area thresholds
    README.md                scores and the commands that reproduce the file

and a local git tag  <name>-lb<score>  on that commit.  Nothing in the working tree is modified;
releases/ is git-ignored (weights and CSV files are large).  docs/submissions/index.json (tracked) lists all
snapshots with their scores (the best one is the entry with the highest public score).

    python scripts/snapshot_submission.py --name sub04_vitl_e80_s15ft --lb 0.78181 --local 0.8177
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_command(a):
    """Rebuild the train.py command line from the arguments stored in a checkpoint."""
    flags = {"grad_ckpt", "freeze_base", "no_aug", "compile", "vflip", "rot90"}
    skip = {"workers", "max_iters"}
    parts = ["python code/train.py"]
    for k, v in a.items():
        if k in skip or v in (None, "", 0, 0.0, False) and k not in ("fold", "seed"):
            continue
        key = "--" + k.replace("_", "-")
        if k in flags:
            parts.append(key)
        elif isinstance(v, (list, tuple)):
            parts.append(f"{key} {' '.join(str(x) for x in v)}")
        else:
            parts.append(f"{key} {v}")
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="basename of the submission CSV, without .csv")
    ap.add_argument("--lb", type=float, required=True, help="public leaderboard score returned by Kaggle")
    ap.add_argument("--local", type=float, default=None, help="local validation score (if there is one)")
    ap.add_argument("--submitted", default="", help="submission time, e.g. '2026-12-06 17:34'")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    os.chdir(REPO)

    man_path = f"docs/submissions/{args.name}.json"
    man = json.load(open(man_path))
    assert sha256(man["csv"]) == man["sha256"], "the CSV on disk is not the file described by the manifest"
    out = f"releases/{args.name}"
    os.makedirs(f"{out}/weights", exist_ok=True)

    shutil.copy2(man["csv"], f"{out}/submission.csv")
    commit = man["git_commit"]
    subprocess.run(["git", "archive", "--format=zip", "-o", f"{out}/source_{commit[:7]}.zip", commit], check=True)

    # checkpoints of the submission and, for fine-tuned models, every checkpoint they were initialised from
    chain, todo = [], [(m["ckpt"], m["train_args"]) for m in man["models"]]
    while todo:
        src, a = todo.pop(0)
        if src in [c[0] for c in chain]:
            continue
        chain.append((src, a))
        if a.get("init"):
            cfg = os.path.join(os.path.dirname(a["init"]), "config.json")
            todo.append((a["init"], json.load(open(cfg))))
    weights = []
    for src, a in chain:
        dst = f"{out}/weights/{os.path.basename(os.path.dirname(src))}.pt"
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        weights.append({"run": os.path.basename(os.path.dirname(src)), "file": dst, "sha256": sha256(dst),
                        "same_as_runs_dir": sha256(src) == sha256(dst), "train_command": train_command(a)})
    cmd = man["command"].split()
    if "--min-area" in cmd:
        shutil.copy2(cmd[cmd.index("--min-area") + 1], f"{out}/weights/min_area.json")
    if "--eiou-gate" in cmd:
        shutil.copy2(cmd[cmd.index("--eiou-gate") + 1], f"{out}/weights/eiou_gate.json")

    man.update({"lb_public": args.lb, "local_val": args.local, "submitted": args.submitted, "note": args.note,
                "weights": weights, "snapshot_created": time.strftime("%Y-%m-%d %H:%M:%S")})
    json.dump(man, open(f"{out}/manifest.json", "w"), indent=1, ensure_ascii=False)

    lines = [f"# {args.name}", "",
             f"- public LB: **{args.lb}**" + (f"  |  local validation: {args.local}" if args.local is not None else ""),
             f"- submitted: {args.submitted or 'n/a'}  |  file built: {man['created']}  |  commit: {commit}",
             f"- CSV SHA-256: {man['sha256']}", ""]
    if args.note:
        lines += [args.note, ""]
    lines += ["## Reproduce", "", "```", "python code/data.py                       # decode the PNG files into the cache",
              "python code/analysis/precompute_depth.py  # monocular depth for the dust / fog augmentation"]
    for w in reversed(weights):                                    # base models first, then the models fine-tuned from them
        lines.append(w["train_command"])
    lines += [man["command"], "```", "",
              "The exact step-by-step commands (including how the min-area thresholds were tuned) are in docs/experiments.md,",
              "section 'Kaggle submission record'.  GPU training is not bit-reproducible; expect about +-0.003.", ""]
    open(f"{out}/README.md", "w").write("\n".join(lines))

    tag = f"{args.name}-lb{args.lb:.5f}"
    if subprocess.run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"], capture_output=True).returncode != 0:
        subprocess.run(["git", "tag", "-a", tag, commit, "-m", f"Kaggle submission {args.name}: public LB {args.lb}"], check=True)

    idx_path = "docs/submissions/index.json"
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
    idx[args.name] = {"lb_public": args.lb, "local_val": args.local, "submitted": args.submitted, "commit": commit,
                      "tag": tag, "csv_sha256": man["sha256"], "release_dir": out, "note": args.note}
    json.dump(idx, open(idx_path, "w"), indent=1, ensure_ascii=False)
    best = max(idx, key=lambda k: idx[k]["lb_public"])
    print(f"snapshot: {out}  tag: {tag}  | best so far: {best} ({idx[best]['lb_public']})")


if __name__ == "__main__":
    main()
