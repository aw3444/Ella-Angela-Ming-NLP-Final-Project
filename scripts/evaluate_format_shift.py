
"""Evaluate hallucination detector sensitivity to source formatting."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from data.evaluate import response_score, score_group
from data.format_shift import CONDITIONS, validate
from scripts.evaluate_model import predict_samples


COMPARISONS = (
    ("original", "shuffled"),
    ("original", "instruction_control"),
    ("instruction_control", "prose"),
    ("original", "prose"),
)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    path = Path(path)
    temp = path.with_suffix(".tmp")

    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    temp.replace(path)


def load_datasets(data_dir, limit=None):
    datasets = {
        condition: load_json(
            Path(data_dir) / f"ragtruth_data2txt_test_{condition}.json"
        )
        for condition in CONDITIONS
    }

    validate(datasets)

    if limit is not None:
        datasets = {
            condition: samples[:limit]
            for condition, samples in datasets.items()
        }

    return datasets


def validate_predictions(samples, preds, reference=None):
    assert set(preds) == {x["id"] for x in samples}

    for sample in samples:
        sid = sample["id"]
        probs = preds[sid]["token_probs"]
        offsets = preds[sid]["offsets"]

        assert len(probs) == len(offsets), sid
        assert all(0 <= p <= 1 for p in probs), sid
        assert all(
            0 <= start <= end <= len(sample["answer"])
            for start, end in offsets
        ), sid

        if reference is not None:
            assert offsets == reference[sid]["offsets"], (
                f"Offset mismatch for {sid}"
            )


def paired_metrics(samples, reference, transformed, threshold):
    """Measure paired changes in response-level predictions."""
    y_true = np.array([bool(x["labels"]) for x in samples])

    ref_scores = np.array([
        response_score(reference[x["id"]]) for x in samples
    ])
    trans_scores = np.array([
        response_score(transformed[x["id"]]) for x in samples
    ])

    ref_pred = ref_scores > threshold
    trans_pred = trans_scores > threshold

    delta = trans_scores - ref_scores
    flipped = ref_pred != trans_pred

    def summarize(mask):
        n = int(mask.sum())
        return {
            "n": n,
            "mean_signed_score_change": float(delta[mask].mean()) if n else None,
            "mean_absolute_score_change": float(np.abs(delta[mask]).mean()) if n else None,
            "flip_count": int(flipped[mask].sum()),
            "flip_rate": float(flipped[mask].mean()) if n else None,
        }

    def transition(mask, target):
        n = int(mask.sum())
        count = int((mask & target).sum())
        return {
            "count": count,
            "n_reference": n,
            "rate": count / n if n else None,
        }

    return {
        **summarize(np.ones(len(samples), dtype=bool)),
        "faithful": summarize(~y_true),
        "hallucinated": summarize(y_true),
        "new_false_positives": transition(~y_true & ~ref_pred, trans_pred),
        "new_false_negatives": transition(y_true & ref_pred, ~trans_pred),
        "corrected_false_positives": transition(~y_true & ref_pred, ~trans_pred),
        "corrected_false_negatives": transition(y_true & ~ref_pred, trans_pred),
    }


def metric_changes(reference, transformed):
    return {
        "response_f1": transformed["response"]["f1"] - reference["response"]["f1"],
        "span_f1": transformed["span"]["f1"] - reference["span"]["f1"],
        "auroc": (
            transformed["auroc"] - reference["auroc"]
            if reference["auroc"] is not None
            and transformed["auroc"] is not None
            else None
        ),
    }


def print_results(results, comparisons):
    def pct(value):
        return "-" if value is None else f"{100 * value:.1f}"

    print("\nDetection performance:")
    print(f"{'Condition':22s}{'Resp F1':>10s}{'Span F1':>10s}{'AUROC':>10s}")

    for condition, m in results.items():
        print(
            f"{condition:22s}"
            f"{pct(m['response']['f1']):>10s}"
            f"{pct(m['span']['f1']):>10s}"
            f"{pct(m['auroc']):>10s}"
        )

    print("\nPaired comparisons:")
    print(
        f"{'Comparison':38s}{'dResp F1':>10s}"
        f"{'dSpan F1':>10s}{'dAUROC':>10s}"
        f"{'Mean d':>10s}{'Mean |d|':>10s}{'Flip %':>9s}"
    )

    for name, m in comparisons.items():
        changes = m["metric_changes"]
        print(
            f"{name:38s}"
            f"{pct(changes['response_f1']):>10s}"
            f"{pct(changes['span_f1']):>10s}"
            f"{pct(changes['auroc']):>10s}"
            f"{m['mean_signed_score_change']:10.4f}"
            f"{m['mean_absolute_score_change']:10.4f}"
            f"{pct(m['flip_rate']):>9s}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--original_preds", default=None)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--answer_only", action="store_true")
    parser.add_argument("--reuse_predictions", action="store_true")
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.limit is not None and not 1 <= args.limit <= 900:
        parser.error("--limit must be between 1 and 900")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")

    datasets = load_datasets(args.data_dir, args.limit)

    output_dir = Path(args.output_dir)
    if args.limit is not None:
        output_dir /= f"first{args.limit}"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model_path": args.model_path,
        "data_dir": args.data_dir,
        "answer_only": args.answer_only,
        "original_preds": args.original_preds,
        "batch_size": args.batch_size,
        "limit": args.limit,
    }

    metadata_path = output_dir / "run_metadata.json"
    existing_preds = list(output_dir.glob("*_preds.json"))

    if existing_preds:
        if not args.reuse_predictions:
            raise ValueError("Predictions already exist. Use a new output directory or --reuse_predictions.")
        if not metadata_path.exists() or load_json(metadata_path) != metadata:
            raise ValueError("Cached predictions have incompatible run metadata.")

    save_json(metadata, metadata_path)

    model = tokenizer = None
    predictions, results = {}, {}

    for condition, samples in datasets.items():
        print(f"\nEvaluating {condition}: {len(samples)} examples")
        pred_path = output_dir / f"{condition}_preds.json"

        if condition == "original" and args.original_preds:
            print("Loading existing original predictions")
            existing = load_json(args.original_preds)
            preds = {x["id"]: existing[x["id"]] for x in samples}

        elif args.reuse_predictions and pred_path.exists():
            print("Reusing saved predictions")
            preds = load_json(pred_path)

        else:
            if model is None:
                device = (
                    "cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available()
                    else "cpu"
                )
                print(f"Loading {args.model_path} on {device}")
                tokenizer = AutoTokenizer.from_pretrained(args.model_path)
                model = AutoModelForTokenClassification.from_pretrained(
                    args.model_path
                ).to(device)

            preds = predict_samples(
                model, tokenizer, samples,
                answer_only=args.answer_only,
                batch_size=args.batch_size,
            )

        validate_predictions(samples, preds, predictions.get("original"))
        predictions[condition] = preds
        results[condition] = score_group(samples, preds, args.threshold)

        save_json(preds, pred_path)
        save_json(results[condition], output_dir / f"{condition}_results.json")

    samples = datasets["original"]
    comparisons = {}

    for ref, trans in COMPARISONS:
        name = f"{ref}_to_{trans}"
        comparisons[name] = paired_metrics(
            samples, predictions[ref], predictions[trans], args.threshold
        )
        comparisons[name]["metric_changes"] = metric_changes(
            results[ref], results[trans]
        )

    summary = {
        **metadata,
        "threshold": args.threshold,
        "n_examples": len(samples),
        "n_sources": len({x["source_id"] for x in samples}),
        "conditions": results,
        "comparisons": comparisons,
    }

    save_json(summary, output_dir / "format_shift_results.json")
    print_results(results, comparisons)
    print(f"\nSaved results to {output_dir}")


if __name__ == "__main__":
    main()
