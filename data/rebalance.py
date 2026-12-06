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

    for example in samples:
        task = example["task_type"]
        label = int(bool(example["labels"]))
        groups[task][label].append(example)

    return groups


def hallucination_rate(samples):
    return sum(bool(x["labels"]) for x in samples) / len(samples)


def compute_retention_fraction(groups, target_rate):
    """Maximum common retention fraction across tasks."""
    if not 0 < target_rate < 1:
        raise ValueError("Target rate must be between 0 and 1")

    fractions = []

    for task, labels in sorted(groups.items()):
        n_pos = len(labels[1])
        n_neg = len(labels[0])
        n_total = n_pos + n_neg

        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"Missing response class in {task}")

        max_retained = min(
            n_pos / target_rate,
            n_neg / (1 - target_rate),
        )

        fraction = max_retained / n_total
        fractions.append(fraction)

        print(f"{task} maximum retention: {fraction:.4%}")

    return min(fractions)


def create_subsets(train_samples, seed=SEED):
    groups = group_by_task_and_label(train_samples)

    # Preserve the original overall hallucination prevalence.
    target_rate = hallucination_rate(train_samples)

    # Preserve the original relative task proportions.
    retention = compute_retention_fraction(groups, target_rate)

    print(f"\nTarget prevalence: {target_rate:.4%}")
    print(f"Common retention fraction: {retention:.4%}")

    rng = random.Random(seed)

    rebalanced = []
    size_matched = []

    for task, labels in sorted(groups.items()):
        positives = labels[1].copy()
        negatives = labels[0].copy()

        n_pos = len(positives)
        n_neg = len(negatives)
        n_total = n_pos + n_neg

        original_rate = n_pos / n_total

        # Same number of examples for this task in both subsets.
        target_size = math.floor(retention * n_total)

        # Rebalanced: equalize hallucination prevalence.
        rb_pos = round(target_size * target_rate)
        rb_neg = target_size - rb_pos

        # Size-matched: preserve original hallucination prevalence.
        sm_pos = round(target_size * original_rate)
        sm_neg = target_size - sm_pos

        assert 0 <= rb_pos <= n_pos
        assert 0 <= rb_neg <= n_neg
        assert 0 <= sm_pos <= n_pos
        assert 0 <= sm_neg <= n_neg

        # Shared random ordering maximizes overlap between subsets.
        rng.shuffle(positives)
        rng.shuffle(negatives)

        rebalanced.extend(positives[:rb_pos])
        rebalanced.extend(negatives[:rb_neg])

        size_matched.extend(positives[:sm_pos])
        size_matched.extend(negatives[:sm_neg])

    rng.shuffle(rebalanced)
    rng.shuffle(size_matched)

    return rebalanced, size_matched, target_rate, retention


def verify_subsets(original, rebalanced, size_matched):
    original_groups = group_by_task_and_label(original)
    rb_groups = group_by_task_and_label(rebalanced)
    sm_groups = group_by_task_and_label(size_matched)

    assert set(original_groups) == set(rb_groups) == set(sm_groups)
    assert len(rebalanced) == len(size_matched)

    original_ids = {x["id"] for x in original}
    original_rate = hallucination_rate(original)

    # Check that subsets contain unique original training examples.
    for subset in (rebalanced, size_matched):
        ids = {x["id"] for x in subset}

        assert len(ids) == len(subset)
        assert ids.issubset(original_ids)
        assert all(x["split"] == "train" for x in subset)

    print("\nPer-task statistics:")

    for task in sorted(original_groups):
        orig_pos = len(original_groups[task][1])
        orig_neg = len(original_groups[task][0])

        rb_pos = len(rb_groups[task][1])
        rb_neg = len(rb_groups[task][0])

        sm_pos = len(sm_groups[task][1])
        sm_neg = len(sm_groups[task][0])

        orig_count = orig_pos + orig_neg
        rb_count = rb_pos + rb_neg
        sm_count = sm_pos + sm_neg

        assert rb_count == sm_count
        assert rb_count > 0

        orig_task_rate = orig_pos / orig_count
        rb_rate = rb_pos / rb_count
        sm_rate = sm_pos / sm_count

        # Rebalanced prevalence matches the overall target.
        assert abs(rb_rate - original_rate) <= 1 / rb_count

        # Size-matched prevalence matches original task prevalence.
        assert abs(sm_rate - orig_task_rate) <= 1 / sm_count

        # Original task proportions are preserved.
        orig_proportion = orig_count / len(original)
        rb_proportion = rb_count / len(rebalanced)

        assert abs(orig_proportion - rb_proportion) < 0.001

        print(f"\n{task}:")
        print(f"  Original:     {orig_count} ({orig_task_rate:.4%})")
        print(f"  Rebalanced:   {rb_count} ({rb_rate:.4%})")
        print(f"  Size-matched: {sm_count} ({sm_rate:.4%})")

    rb_rate = hallucination_rate(rebalanced)
    sm_rate = hallucination_rate(size_matched)

    # Match overall prevalence, allowing for integer rounding.
    assert abs(rb_rate - original_rate) < 0.001
    assert abs(sm_rate - original_rate) < 0.001
    assert abs(rb_rate - sm_rate) < 0.001

    print("\nOverall training statistics:")
    print(f"Original:     {len(original)} ({original_rate:.4%})")
    print(f"Rebalanced:   {len(rebalanced)} ({rb_rate:.4%})")
    print(f"Size-matched: {len(size_matched)} ({sm_rate:.4%})")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/processed/ragtruth_data.json",
    )
    parser.add_argument(
        "--output_dir",
        default="data/processed",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    args = parser.parse_args()

    with open(args.data, encoding="utf-8") as f:
        samples = json.load(f)

    train_samples = [
        x for x in samples if x["split"] == "train"
    ]

    other_samples = [
        x for x in samples if x["split"] != "train"
    ]

    print(f"Original training examples: {len(train_samples)}")
    print(f"Sampling seed: {args.seed}")

    (
        rebalanced_train,
        size_matched_train,
        target_rate,
        retention,
    ) = create_subsets(train_samples, seed=args.seed)

    verify_subsets(
        train_samples,
        rebalanced_train,
        size_matched_train,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    variants = {
        "rebalanced": rebalanced_train,
        "size_matched": size_matched_train,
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
            json.dumps(dataset, ensure_ascii=False),
            encoding="utf-8",
        )

        stats_path.write_text(
            json.dumps(stats, indent=2),
            encoding="utf-8",
        )

        print(f"\nSaved dataset to {data_path}")
        print(f"Saved statistics to {stats_path}")


if __name__ == "__main__":
    main()