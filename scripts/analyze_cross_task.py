"""Cross-task AUROC: hallucinated test answers of one task against faithful test answers of another.

Run from the repository root with: python -m scripts.analyze_cross_task
"""
import argparse
import json
from pathlib import Path

from sklearn.metrics import roc_auc_score

from data.evaluate import TASKS, response_score

# detectors without saved files, such as PoE before its run, are skipped
DETECTORS = {
    "task_only": ("results/task_only/test_preds.json", "results/task_only/test_results.json"),
    "standard": ("results/standard/seed_123/test_preds.json", "results/standard/seed_123/test_results.json"),
    "answer_only": ("results/answer_only/seed_123/test_answer_only_preds.json",
                    "results/answer_only/seed_123/test_answer_only_results.json"),
    "rebalanced": ("results/rebalanced/seed_123/test_preds.json", "results/rebalanced/seed_123/test_results.json"),
    "size_matched": ("results/size_matched/seed_123/test_preds.json",
                     "results/size_matched/seed_123/test_results.json"),
    "lettucedetect": ("results/lettucedetect/test_preds.json", "results/lettucedetect/test_results.json"),
    "poe": ("results/poe/seed_123/test_preds.json", "results/poe/seed_123/test_results.json"),
}


def cross_task_auroc(samples, preds):
    # matrix[row][column]: hallucinated answers of the row task (positives) against faithful answers of the
    # column task (negatives), scored as in data/evaluate.py; ties count as half, as in score_group
    missing = [x["id"] for x in samples if x["id"] not in preds]
    if missing:
        raise ValueError(f"{len(missing)} answers have no prediction, e.g. {missing[:3]}")

    matrix = {}
    for row_task in TASKS:
        hallucinated = [x for x in samples if x["task_type"] == row_task and x["labels"]]
        matrix[row_task] = {}

        for column_task in TASKS:
            faithful = [x for x in samples if x["task_type"] == column_task and not x["labels"]]

            if not hallucinated or not faithful:
                matrix[row_task][column_task] = None
                continue

            labels = [1] * len(hallucinated) + [0] * len(faithful)
            scores = [response_score(preds[x["id"]]) for x in hallucinated + faithful]
            matrix[row_task][column_task] = float(roc_auc_score(labels, scores))

    return matrix


def format_matrix(matrix):
    def pct(value):
        return "-" if value is None else f"{100 * value:.1f}"

    corner = "halluc \\ faith"
    lines = [f"{corner:14s}" + "".join(f"{task:>10s}" for task in TASKS)]
    for row_task in TASKS:
        lines.append(f"{row_task:14s}" + "".join(f"{pct(matrix[row_task][column_task]):>10s}"
                                                 for column_task in TASKS))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/ragtruth_data.json")
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS.keys(), default=list(DETECTORS))
    parser.add_argument("--output", default="results/cross_task/test_cross_task_auroc.json")
    args = parser.parse_args()

    with open(args.data, encoding="utf-8") as f:
        samples = [x for x in json.load(f) if x["split"] == "test"]

    hallucinated_counts = {task: sum(1 for x in samples if x["task_type"] == task and x["labels"])
                           for task in TASKS}
    faithful_counts = {task: sum(1 for x in samples if x["task_type"] == task and not x["labels"])
                       for task in TASKS}

    output = {
        "split": "test",
        "orientation": "matrix[row][column]: AUROC of hallucinated answers from the row task (positives) "
                       "against faithful answers from the column task (negatives)",
        "hallucinated_answers": hallucinated_counts,
        "faithful_answers": faithful_counts,
        "detectors": {},
        "skipped": {},
    }

    for detector in args.detectors:
        preds_path, results_path = DETECTORS[detector]
        if not Path(preds_path).exists() or not Path(results_path).exists():
            output["skipped"][detector] = f"needs {preds_path} and {results_path}"
            print(f"Skipping {detector}: needs {preds_path} and {results_path}")
            continue

        with open(preds_path, encoding="utf-8") as f:
            preds = json.load(f)
        with open(results_path, encoding="utf-8") as f:
            saved_results = json.load(f)

        matrix = cross_task_auroc(samples, preds)

        # the diagonal must reproduce the saved within-task AUROC
        for task in TASKS:
            diagonal = matrix[task][task]
            saved = saved_results[task]["auroc"]
            if diagonal is None or saved is None:
                matches = diagonal is None and saved is None
            else:
                matches = abs(diagonal - saved) <= 1e-9  # equal up to floating-point rounding
            if not matches:
                raise ValueError(f"{detector}: {task} diagonal {diagonal} differs from saved AUROC {saved}")

        # pooled AUROC is the pair-weighted average of all nine cells
        cell_values = [matrix[row][column] for row in TASKS for column in TASKS]
        pooled_from_cells = None
        if None not in cell_values:
            pair_count = sum(hallucinated_counts.values()) * sum(faithful_counts.values())
            weighted_sum = sum(hallucinated_counts[row] * faithful_counts[column] * matrix[row][column]
                               for row in TASKS for column in TASKS)
            pooled_from_cells = weighted_sum / pair_count
            if abs(pooled_from_cells - saved_results["ALL"]["auroc"]) > 1e-9:
                raise ValueError(f"{detector}: pooled AUROC from cells {pooled_from_cells} "
                                 f"differs from saved {saved_results['ALL']['auroc']}")

        output["detectors"][detector] = {
            "predictions": preds_path,
            "matrix": matrix,
            "pooled_auroc_from_cells": pooled_from_cells,
        }

        print(f"\n{detector} (rows: hallucinated answers, columns: faithful answers)")
        print(format_matrix(matrix))
        print(f"diagonal matches {results_path}")
        if pooled_from_cells is not None:
            print(f"pooled AUROC rebuilt from the cells: {100 * pooled_from_cells:.1f}, matches {results_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved {output_path}")


if __name__ == "__main__":
    main()
