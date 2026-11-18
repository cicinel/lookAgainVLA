"""Build paper figures from saved artefacts only (no re-runs).
Each fig_* function skips gracefully (prints 'missing <path>') if inputs are absent.
Run: .venv-act/bin/python paper/make_figures.py
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROLL = ROOT / "exp1" / "rollouts"
CLV3 = ROOT / "exp1" / "closed_loop_v3"
FIGS = ROOT / "paper" / "figures"
BENCH = ROOT / ".claude" / "worktrees" / "exp0-conflict-marks" / "benchmarks"
sys.path.insert(0, str(BENCH))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote paper/figures/{name}.pdf/.png")


def fig_k_sweep():
    fig, ax = plt.subplots(figsize=(4.2, 3))
    jobs = [("mimicgen", t, [50, 25, 10, 5]) for t in ("stack", "square", "coffee")]
    jobs.append(("libero_10", "task7", [50, 25, 10]))
    n_done = 0
    for bench, task, ks in jobs:
        xs, ys, los, his, labels = [], [], [], [], []
        for k in ks:
            p = ROLL / bench / task / f"exec_{k}.json"
            if not p.exists():
                print(f"missing {p}")
                continue
            d = json.loads(p.read_text())
            rolls = d["rollouts"]
            n = len(rolls)
            succ = sum(r["success"] for r in rolls)
            m, lo, hi = wilson(succ, n)
            xs.append(np.mean([r["queries"] for r in rolls]))
            ys.append(m); los.append(m - lo); his.append(hi - m)
            labels.append(f"k={k}")
        if xs:
            ax.errorbar(xs, ys, yerr=[los, his], marker="o", capsize=3, label=task)
            for x, y, lb in zip(xs, ys, labels):
                ax.annotate(lb, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
            n_done += 1
    if not n_done:
        return
    ax.set_xlabel("mean queries per episode")
    ax.set_ylabel("success")
    ax.legend(fontsize=8)
    save(fig, "fig_k_sweep")


def fig_branch_progress():
    from analyze_v3 import load_raw
    tasks = ["stack", "square", "coffee", "stack_three", "coffee_preparation", "task7"]
    found = [t for t in tasks if (CLV3 / t / "branches.npz").exists()
             or list(CLV3.glob(f"{t}@*/branches.npz"))]
    if not found:
        print(f"missing {CLV3}/<task>/branches.npz")
        return
    n = len(found)
    cols, rows = 3, int(np.ceil(n / 3))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    bins = np.linspace(0, 1, 11)
    for ax, task in zip(axes, found):
        z, priv, eps = load_raw(task)
        prog = np.asarray(z["progress"], float)
        delta = z["query_success"].astype(float) - z["shift_success"].astype(float)
        ys, xs = [], []
        for i in range(10):
            m = (prog >= bins[i]) & (prog < bins[i + 1])
            if m.sum():
                xs.append((bins[i] + bins[i + 1]) / 2)
                ys.append(delta[m].mean())
        ax.plot(xs, ys, marker="o", ms=3, label="query − shift")
        if task == "stack" and "placebo_success" in z and "restore_success" in z:
            ctl = z["placebo_success"].astype(float) - z["restore_success"].astype(float)
            ys2 = [ctl[(prog >= bins[i]) & (prog < bins[i + 1])].mean()
                   for i in range(10) if ((prog >= bins[i]) & (prog < bins[i + 1])).sum()]
            ax.plot(xs[:len(ys2)], ys2, marker="s", ms=3, ls="--", label="placebo − restore")
        ax.axhline(0, color="k", lw=0.5, alpha=0.4)
        ax.set_title(task, fontsize=9)
        ax.set_xlabel("progress u/max_steps")
        ax.set_ylabel("Δ success")
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(fontsize=7)
    save(fig, "fig_branch_progress")


def fig_matched_budget():
    FAMILY = {"u": ("uniform", "C0"), "f": ("timetable", "C1"), "g": ("stage rule", "C2")}
    jobs = [("stack", "_pilot", ["nominal", "slip_10_5", "push_40_10", "noise_0.1"], "f_10_25_60"),
            ("square", "_pilot", ["nominal", "slip_10_2", "noise_0.05"], "f_10_25_75"),
            ("coffee", "_pilot", ["nominal", "slip_10_5", "noise_0.05"], "f_10_25_110")]
    panels = []
    for task, tag, conds, ref in jobs:
        d = ROLL / "mimicgen" / task
        if not d.exists():
            print(f"missing {d}")
            continue
        per = {}
        for p in sorted(d.glob(f"sched_*{tag}.json")):
            parts = p.stem[len("sched_"):-len(tag)].split("__")
            sched = parts[0]
            trig, pert = "", "nominal"
            for x in parts[1:]:
                if re.match(r"^(push|slip|noise)_", x):
                    pert = x
                elif re.match(r"^(track|grip|img|rand)_", x):
                    trig = x.split("_")[0]
            d2 = json.loads(p.read_text())
            rolls = [r for r in d2["rollouts"] if "error" not in r]
            if not rolls:
                continue
            fam_key = sched[0]
            family = ("u_25+trigger" if trig else FAMILY.get(fam_key, ("other", "C7"))[0])
            if trig and fam_key == "f":
                family = "timetable+trigger"
            col = {"uniform": "C0", "timetable": "C1", "stage rule": "C2",
                   "u_25+trigger": "C3", "timetable+trigger": "C4", "other": "C7"}[family]
            per.setdefault(pert, {})[sched + ("+" + trig if trig else "")] = (
                np.mean([r["success"] for r in rolls]),
                np.mean([r["queries"] for r in rolls]), family, col)
        for c in conds:
            if c in per:
                panels.append((task, c, per[c], ref))
    if not panels:
        print("missing pilot sched_*.json sets")
        return
    n = len(panels)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.6 * rows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    seen = {}
    for ax, (task, cond, methods, ref) in zip(axes, panels):
        for meth, (succ, q, fam, col) in methods.items():
            ax.scatter(q, succ, c=col, s=18, alpha=0.8, edgecolor="none")
            ax.annotate(meth, (q, succ), fontsize=4.5, xytext=(2, 2), textcoords="offset points")
            seen.setdefault(fam, col)
        if ref in methods:
            ax.scatter(*methods[ref][1::-1][::-1] if False else (methods[ref][1], methods[ref][0]),
                       facecolor="none", edgecolor="k", s=60, linewidth=1)
        ax.set_title(f"{task} · {cond}", fontsize=8)
        ax.set_xlabel("mean queries")
        ax.set_ylabel("success")
    for ax in axes[n:]:
        ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", c=c, label=f) for f, c in seen.items()]
    fig.legend(handles=handles, fontsize=7, loc="lower right")
    save(fig, "fig_matched_budget")


def _parse_mlohi(s):
    m = re.match(r"([+-]?[0-9.]+)\s*\[([+-]?[0-9.]+),\s*([+-]?[0-9.]+)\]", s.strip())
    return (float(m.group(1)), float(m.group(2)), float(m.group(3))) if m else (np.nan,) * 3


def fig_ceiling():
    p = CLV3 / "ceiling_v3.csv"
    if not p.exists():
        print(f"missing {p}")
        return
    rows = {r["task"]: r for r in csv.DictReader(p.open())}
    if not rows:
        return
    cols = ["oracle", "random", "stage", "stage_out", "priv_near"]
    tasks = list(rows)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    x = np.arange(len(tasks))
    w = 0.16
    for i, c in enumerate(cols):
        ms, los, his = [], [], []
        for t in tasks:
            m, lo, hi = _parse_mlohi(rows[t].get(c, "nan [nan, nan]"))
            ms.append(m); los.append(m - lo); his.append(hi - m)
        ax.bar(x + (i - 2) * w, ms, w, yerr=[los, his], capsize=2, label=c)
    ax.set_xticks(x, tasks, rotation=20, ha="right")
    ax.set_ylabel("Δ success vs base")
    ax.legend(fontsize=7)
    save(fig, "fig_ceiling")


def fig_cue_auroc():
    p = CLV3 / "cues_v3.csv"
    q = CLV3 / "value_head_v3.csv"
    if not p.exists() and not q.exists():
        print(f"missing {p} and {q}")
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
    if p.exists():
        ax = axes[0]
        rows = {r["task"]: r for r in csv.DictReader(p.open())}
        cues = ["sens_img", "sens_img_ratio", "sens_qpos", "disagree", "tsq", "priv_dist"]
        tasks = list(rows)
        x = np.arange(len(cues))
        w = 0.8 / max(len(tasks), 1)
        for i, t in enumerate(tasks):
            raw = [float(rows[t].get(c, "nan")) for c in cues]
            wt = [float(rows[t].get(f"{c}|time", "nan")) for c in cues]
            ax.bar(x + i * w - 0.4 + w / 2, raw, w, alpha=0.45, label=f"{t} raw")
            ax.bar(x + i * w - 0.4 + w / 2, wt, w, fill=False, edgecolor=f"C{i}", hatch="//",
                   label=f"{t} |time")
        te = [float(rows[t].get("time_early", "nan")) for t in tasks]
        for i, v in enumerate(te):
            ax.axhline(v, color=f"C{i}", lw=0.8, ls=":")
        ax.set_xticks(x, cues, rotation=30, ha="right")
        ax.set_ylabel("AUROC")
        ax.set_title("cue AUROC (open = within-time)", fontsize=9)
        ax.legend(fontsize=5, ncol=2)
    else:
        print(f"missing {p}")
    if q.exists():
        ax = axes[1]
        rows = {r["task"]: r for r in csv.DictReader(q.open())}
        kinds = ["time", "time+stage", "feat", "feat_only"]
        tasks = list(rows)
        x = np.arange(len(kinds))
        w = 0.8 / max(len(tasks), 1)
        for i, t in enumerate(tasks):
            raw = [float(rows[t].get(f"{k}_auroc", "nan")) for k in kinds]
            wt = [float(rows[t].get(f"{k}_auroc|time", "nan")) for k in kinds]
            ax.bar(x + i * w - 0.4 + w / 2, raw, w, alpha=0.45, label=f"{t} raw")
            ax.bar(x + i * w - 0.4 + w / 2, wt, w, fill=False, edgecolor=f"C{i}", hatch="//",
                   label=f"{t} |time")
        ax.set_xticks(x, kinds, rotation=20, ha="right")
        ax.set_ylabel("AUROC")
        ax.set_title("value-head AUROC (open = within-time)", fontsize=9)
        ax.legend(fontsize=5, ncol=2)
    else:
        print(f"missing {q}")
    fig.tight_layout()
    save(fig, "fig_cue_auroc")


def fig_latency():
    """Success vs. inference latency per schedule, from exp1/rollouts/latency_summary.csv
    (benchmarks/analyze_latency.py; L=0 = the matching nominal file on the same seeds)."""
    p = ROLL / "latency_summary.csv"
    if not p.exists():
        print(f"missing {p}")
        return
    rows = list(csv.DictReader(p.open()))
    tasks = [t for t in ("stack", "square", "coffee") if any(r["task"] == t for r in rows)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3 * len(tasks), 3), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        tr = [r for r in rows if r["task"] == task]
        for i, m in enumerate(sorted({r["method"] for r in tr})):
            pts = sorted((int(r["latency"]), float(r["success"])) for r in tr if r["method"] == m)
            label = re.sub(r"__img_[0-9.]+", "+img", m)
            ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o", ms=3, lw=1, color=f"C{i}", label=label)
        ax.set_title(task, fontsize=9)
        ax.set_xlabel("latency L (steps)")
        ax.set_ylabel("success")
        ax.set_xticks([0, 2, 5, 10])
    axes[0][-1].legend(fontsize=6)
    fig.tight_layout()
    save(fig, "fig_latency")


if __name__ == "__main__":
    fig_k_sweep()
    fig_branch_progress()
    fig_matched_budget()
    fig_ceiling()
    fig_cue_auroc()
    fig_latency()
