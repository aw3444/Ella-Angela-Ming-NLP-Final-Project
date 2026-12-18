
"""Paired source-level bootstrap comparisons between detectors."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from data.evaluate import TASKS, response_score, predicted_spans, _char_mask


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare(samples, preds, threshold):
    """Precompute response scores and character-level span counts."""
    scores = np.array([response_score(preds[x["id"]]) for x in samples])
    spans = []

    for x in samples:
        length = len(x["answer"])
        gold = _char_mask(
            [(lab["start"], lab["end"]) for lab in x["labels"]], length
        )
        pred = _char_mask(predicted_spans(preds[x["id"]], threshold), length)
        spans.append([(gold & pred).sum(), pred.sum(), gold.sum()])

    return {
        "scores": scores,
        "flagged": scores > threshold,
        "labels": np.array([bool(x["labels"]) for x in samples]),
        "spans": np.array(spans),
        "tasks": np.array([x["task_type"] for x in samples]),
    }


def f1(tp, n_pred, n_gold):
    return 2 * tp / (n_pred + n_gold) if n_pred + n_gold else 0.0


def auc(labels, scores):
    return roc_auc_score(labels, scores) if len(np.unique(labels)) == 2 else np.nan


def metrics(data, idx):
    y, p = data["labels"][idx], data["flagged"][idx]
    return {
        "response_f1": f1((y & p).sum(), p.sum(), y.sum()),
        "span_f1": f1(*data["spans"][idx].sum(axis=0)),
        "auroc": auc(y, data["scores"][idx]),
    }


def subtract(a, b):
    return {k: a[k] - b[k] for k in a}


def average(results):
    return {
        k: np.mean([r[k] for r in results])
        for k in results[0]
    }


def main_metrics(data, idx):
    result = metrics(data, idx)
    per_task = [
        metrics(data, idx[data["tasks"][idx] == task])
        for task in TASKS
    ]
    result.update({
        f"macro_{k}": v for k, v in average(per_task).items()
    })

    y, p = data["labels"][idx], data["flagged"][idx]
    result.update({
        "fpr_reduction": -np.mean(p[~y]) if (~y).any() else np.nan,
        "fnr_reduction": -np.mean(~p[y]) if y.any() else np.nan,
    })
    return result


def cross_task_metrics(data, idx):
    tasks, labels = data["tasks"][idx], data["labels"][idx]
    result = {}

    for row in TASKS:
        for col in TASKS:
            selected = idx[
                ((tasks == row) & labels)
                | ((tasks == col) & ~labels)
            ]
            result[f"{row}_vs_{col}"] = auc(
                data["labels"][selected], data["scores"][selected]
            )

    return result


def shift_metrics(ref, trans, idx):
    return {
        **subtract(metrics(ref, idx), metrics(trans, idx)),
        "flip_rate": np.mean(ref["flagged"][idx] != trans["flagged"][idx]),
        "mean_absolute_score_change": np.mean(
            np.abs(ref["scores"][idx] - trans["scores"][idx])
        ),
    }


def bootstrap(samples, statistic, n_boot, seed):
    """Paired cluster bootstrap, stratified by task."""
    groups = defaultdict(lambda: defaultdict(list))
    for i, x in enumerate(samples):
        groups[x["task_type"]][x["source_id"]].append(i)

    clusters = [list(sources.values()) for sources in groups.values()]
    rng = np.random.default_rng(seed)
    observed = statistic(np.arange(len(samples)))
    draws = defaultdict(list)

    for _ in range(n_boot):
        idx = np.concatenate([
            group[i]
            for group in clusters
            for i in rng.integers(len(group), size=len(group))
        ])
        for k, v in statistic(idx).items():
            draws[k].append(v)

    results = {}
    for k, value in observed.items():
        valid = np.array(draws[k])
        valid = valid[np.isfinite(valid)]

        if not len(valid) or not np.isfinite(value):
            results[k] = None
            continue

        low, high = np.percentile(valid, [2.5, 97.5])
        results[k] = {
            "difference": float(value),
            "ci_95": [float(low), float(high)],
            "excludes_zero": bool(low > 0 or high < 0),
            "n_valid_bootstrap": len(valid),
        }

    return results


def load_detector(model, seed, samples, analysis="main"):
    root = Path("results")
    if analysis in ("format_shift", "ragognize"):
        root = root / analysis

    directory = root / model / f"seed_{seed}"
    name = "format_shift" if analysis == "format_shift" else "test"
    threshold = load_json(directory / f"{name}_results.json")["threshold"]

    def load(condition):
        return prepare(
            samples, load_json(directory / f"{condition}_preds.json"), threshold
        )

    if analysis == "format_shift":
        return {
            c: load(c)
            for c in ("original", "shuffled", "instruction_control", "prose")
        }

    return load("test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        choices=["main", "cross_task", "format_shift", "ragognize", "all"],
        default="all"
    )
    parser.add_argument("--baseline", default="standard")
    parser.add_argument("--candidate", default="poe")
    parser.add_argument("--seeds", type=int, nargs="+", default=[123])
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=42)
    parser.add_argument("--data", default=None)
    parser.add_argument("--output_dir", default="results/significance")
    args = parser.parse_args()

    if args.data is None:
        args.data = (
            "data/processed/ragognize_data.json"
            if args.analysis == "ragognize"
            else "data/processed/ragtruth_data.json"
        )

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Training seeds must be unique.")
    if args.n_boot < 1:
        parser.error("--n_boot must be positive.")

    samples = [x for x in load_json(args.data) if x["split"] == "test"]
    results = {}

    def run(name, samples, statistic):
        print(f"\n{name}")
        results[name] = bootstrap(
            samples, statistic, args.n_boot, args.bootstrap_seed
        )

        for k, v in results[name].items():
            if v is not None:
                low, high = v["ci_95"]
                star = "*" if v["excludes_zero"] else ""
                print(f"{k:30s} {100*v['difference']:+7.2f} "
                      f"[{100*low:+.2f}, {100*high:+.2f}] {star}")

    def load_pairs(samples, analysis="main"):
        return [
            (
                load_detector(args.baseline, seed, samples, analysis),
                load_detector(args.candidate, seed, samples, analysis),
            )
            for seed in args.seeds
        ]

    print(f"{args.baseline} vs {args.candidate}; seeds {args.seeds}")

    if args.analysis in ("main", "cross_task", "all"):
        pairs = load_pairs(samples)

        for name, metric in (
            ("main", main_metrics), ("cross_task", cross_task_metrics)
        ):
            if args.analysis in (name, "all"):
                run(name, samples, lambda idx: average([
                    subtract(metric(cand, idx), metric(base, idx))
                    for base, cand in pairs
                ]))

    if args.analysis in ("format_shift", "all"):
        samples = [x for x in samples if x["task_type"] == "Data2txt"]
        pairs = load_pairs(samples, analysis="format_shift")

        for ref, trans in (
            ("original", "shuffled"),
            ("original", "prose"),
            ("instruction_control", "prose"),
        ):
            run(f"{ref}_to_{trans}", samples, lambda idx: average([
                subtract(
                    shift_metrics(base[ref], base[trans], idx),
                    shift_metrics(cand[ref], cand[trans], idx),
                )
                for base, cand in pairs
            ]))

    if args.analysis == "ragognize":
        pairs = load_pairs(samples, analysis="ragognize")

        run("ragognize", samples, lambda idx: average([
            subtract(metrics(cand, idx), metrics(base, idx))
            for base, cand in pairs
        ]))

    seed_name = (
        f"seed_{args.seeds[0]}" if len(args.seeds) == 1
        else "seeds_" + "_".join(map(str, sorted(args.seeds)))
    )
    directory = (
        Path(args.output_dir)
        / f"{args.baseline}_vs_{args.candidate}"
        / seed_name
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{args.analysis}.json"
    path.write_text(json.dumps({
        "settings": vars(args), "results": results
    }, indent=2, allow_nan=False))
    print(f"\nSaved results to {path}")


if __name__ == "__main__":
    main()
