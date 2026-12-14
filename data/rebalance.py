
"""Create rebalanced and size-matched RAGTruth training datasets."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from data.prepare_ragtruth import compute_stats, check_samples


SEED = 42


def group_by_task_and_label(samples):
    groups = defaultdict(lambda: {0: [], 1: []})
    for x in samples:
        groups[x["task_type"]][int(bool(x["labels"]))].append(x)
    return groups


def hallucination_rate(samples):
    return sum(bool(x["labels"]) for x in samples) / len(samples)


def compute_retention_fraction(groups, target_rate):
    """Maximum common retention fraction across tasks."""
    if not 0 < target_rate < 1:
        raise ValueError("Target rate must be between 0 and 1")

    fractions = []

    for task, labels in sorted(groups.items()):
        n_neg, n_pos = len(labels[0]), len(labels[1])

        if not n_pos or not n_neg:
            raise ValueError(f"Missing response class in {task}")

        fraction = min(
            n_pos / target_rate,
            n_neg / (1 - target_rate),
        ) / (n_pos + n_neg)

        fractions.append(fraction)
        print(f"{task} maximum retention: {fraction:.4%}")

    return min(fractions)


def create_subsets(train_samples, seed=SEED):
    groups = group_by_task_and_label(train_samples)

    # Preserve overall prevalence and relative task proportions.
    target_rate = hallucination_rate(train_samples)
    retention = compute_retention_fraction(groups, target_rate)

    print(f"\nTarget prevalence: {target_rate:.4%}")
    print(f"Common retention fraction: {retention:.4%}")

    rng = random.Random(seed)
    rebalanced, size_matched = [], []

    for task, labels in sorted(groups.items()):
        positives = labels[1].copy()
        negatives = labels[0].copy()

        n_total = len(positives) + len(negatives)
        target_size = math.floor(retention * n_total)
        original_rate = len(positives) / n_total

        # Shared random ordering maximizes overlap between subsets.
        rng.shuffle(positives)
        rng.shuffle(negatives)

        # Rebalanced equalizes prevalence; size-matched preserves it.
        for subset, rate in (
            (rebalanced, target_rate),
            (size_matched, original_rate),
        ):
            n_pos = round(target_size * rate)
            n_neg = target_size - n_pos

            assert 0 <= n_pos <= len(positives)
            assert 0 <= n_neg <= len(negatives)

            subset.extend(positives[:n_pos])
            subset.extend(negatives[:n_neg])

    rng.shuffle(rebalanced)
    rng.shuffle(size_matched)

    return rebalanced, size_matched, target_rate, retention


def verify_subsets(original, rebalanced, size_matched):
    assert len(rebalanced) == len(size_matched)

    original_ids = {x["id"] for x in original}
    original_rate = hallucination_rate(original)

    for subset in (rebalanced, size_matched):
        ids = {x["id"] for x in subset}

        assert len(ids) == len(subset)
        assert ids <= original_ids
        assert all(x["split"] == "train" for x in subset)

    groups = [
        group_by_task_and_label(samples)
        for samples in (original, rebalanced, size_matched)
    ]

    assert set(groups[0]) == set(groups[1]) == set(groups[2])

    print("\nPer-task statistics:")

    for task in sorted(groups[0]):
        orig, rb, sm = [
            group[task][0] + group[task][1]
            for group in groups
        ]

        orig_rate, rb_rate, sm_rate = map(
            hallucination_rate, (orig, rb, sm)
        )

        assert len(rb) == len(sm) > 0

        # Preserve the intended prevalence and task proportions.
        assert abs(rb_rate - original_rate) <= 1 / len(rb)
        assert abs(sm_rate - orig_rate) <= 1 / len(sm)
        assert abs(
            len(orig) / len(original)
            - len(rb) / len(rebalanced)
        ) < 0.001

        print(f"\n{task}:")
        print(f"  Original:     {len(orig)} ({orig_rate:.4%})")
        print(f"  Rebalanced:   {len(rb)} ({rb_rate:.4%})")
        print(f"  Size-matched: {len(sm)} ({sm_rate:.4%})")

    rb_rate = hallucination_rate(rebalanced)
    sm_rate = hallucination_rate(size_matched)

    assert abs(rb_rate - original_rate) < 0.001
    assert abs(sm_rate - original_rate) < 0.001
    assert abs(rb_rate - sm_rate) < 0.001

    print("\nOverall training statistics:")
    print(f"Original:     {len(original)} ({original_rate:.4%})")
    print(f"Rebalanced:   {len(rebalanced)} ({rb_rate:.4%})")
    print(f"Size-matched: {len(size_matched)} ({sm_rate:.4%})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/ragtruth_data.json")
    parser.add_argument("--output_dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    samples = json.loads(Path(args.data).read_text(encoding="utf-8"))

    train_samples = [x for x in samples if x["split"] == "train"]
    other_samples = [x for x in samples if x["split"] != "train"]

    print(f"Original training examples: {len(train_samples)}")
    print(f"Sampling seed: {args.seed}")

    rebalanced, size_matched, target_rate, retention = create_subsets(
        train_samples, seed=args.seed
    )

    verify_subsets(train_samples, rebalanced, size_matched)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    variants = {
        "rebalanced": rebalanced,
        "size_matched": size_matched,
    }

    for name, subset in variants.items():
        # Keep dev and test sets unchanged.
        dataset = subset + other_samples

        check_samples(dataset)
        stats = compute_stats(dataset)

        stats["sampling"] = {
            "method": name,
            "seed": args.seed,
            "target_rate": target_rate,
            "retention_fraction": retention,
            "original_train_count": len(train_samples),
            "retained_train_count": len(subset),
        }

        data_path = output_dir / f"ragtruth_{name}.json"
        stats_path = output_dir / f"ragtruth_{name}_stats.json"

        data_path.write_text(
            json.dumps(dataset, ensure_ascii=False), encoding="utf-8"
        )
        stats_path.write_text(
            json.dumps(stats, indent=2), encoding="utf-8"
        )

        print(f"\nSaved dataset to {data_path}")
        print(f"Saved statistics to {stats_path}")


if __name__ == "__main__":
    main()
