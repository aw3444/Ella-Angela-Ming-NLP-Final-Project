"""Standard vs PoE on the test set: where their decisions agree and differ, with examples to inspect.

Run from the repository root with: python -m scripts.analyze_disagreements
"""
import argparse
import json
import random
from pathlib import Path

from data.evaluate import TASKS, predicted_spans, response_score

# every disagreement is one of these, named from the standard detector's point of view
CHANGES = ["poe_fixes_false_positive", "poe_fixes_false_negative", "poe_new_false_positive", "poe_new_false_negative"]
EXAMPLES_PER_GROUP = 2
SELECTION_SEED = 0


def summarize(decisions):
    hallucinated = sum(d["hallucinated"] for d in decisions)
    summary = {"answers": len(decisions), "hallucinated": hallucinated, "faithful": len(decisions) - hallucinated}

    for detector in ["standard", "poe"]:
        flagged = f"{detector}_flagged"
        summary[f"{detector}_confusion"] = {
            "tp": sum(d["hallucinated"] and d[flagged] for d in decisions),
            "fp": sum(not d["hallucinated"] and d[flagged] for d in decisions),
            "fn": sum(d["hallucinated"] and not d[flagged] for d in decisions),
            "tn": sum(not d["hallucinated"] and not d[flagged] for d in decisions),
        }

    summary["agree"] = sum(d["change"] is None for d in decisions)
    summary["disagree"] = len(decisions) - summary["agree"]
    summary["both_wrong"] = sum(d["change"] is None and d["standard_flagged"] != d["hallucinated"] for d in decisions)
    summary["both_correct"] = summary["agree"] - summary["both_wrong"]
    for change in CHANGES:
        summary[change] = sum(d["change"] == change for d in decisions)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/ragtruth_data.json")
    parser.add_argument("--standard_dir", default="results/standard/seed_123")
    parser.add_argument("--poe_dir", default="results/poe/seed_123")
    parser.add_argument("--output", default="results/disagreements/test_standard_vs_poe.json")
    args = parser.parse_args()

    with open(args.data, encoding="utf-8") as f:
        samples = [x for x in json.load(f) if x["split"] == "test"]

    detectors = {}
    for detector, directory in [("standard", args.standard_dir), ("poe", args.poe_dir)]:
        with open(Path(directory) / "test_preds.json", encoding="utf-8") as f:
            preds = json.load(f)
        with open(Path(directory) / "test_results.json", encoding="utf-8") as f:
            results = json.load(f)

        missing = [x["id"] for x in samples if x["id"] not in preds]
        if missing:
            raise ValueError(f"{detector}: {len(missing)} test answers have no prediction, e.g. {missing[:3]}")

        detectors[detector] = {"preds": preds, "results": results, "threshold": results["threshold"]}

    # each detector's decision at its own dev-tuned threshold, with score > threshold as in score_group
    decisions = []
    for x in samples:
        hallucinated = len(x["labels"]) > 0
        decision = {"id": x["id"], "task": x["task_type"], "hallucinated": hallucinated}
        for detector, info in detectors.items():
            score = response_score(info["preds"][x["id"]])
            decision[f"{detector}_score"] = score
            decision[f"{detector}_flagged"] = score > info["threshold"]

        decision["change"] = None
        if decision["standard_flagged"] != decision["poe_flagged"]:
            poe_correct = decision["poe_flagged"] == hallucinated
            if hallucinated:
                decision["change"] = "poe_fixes_false_negative" if poe_correct else "poe_new_false_negative"
            else:
                decision["change"] = "poe_fixes_false_positive" if poe_correct else "poe_new_false_positive"
        decisions.append(decision)

    counts = {"ALL": summarize(decisions)}
    for task in TASKS:
        counts[task] = summarize([d for d in decisions if d["task"] == task])

    # the confusion matrices rebuilt here must reproduce the saved response-level results
    for scope, summary in counts.items():
        for detector, info in detectors.items():
            confusion = summary[f"{detector}_confusion"]
            saved = info["results"][scope]
            flagged = confusion["tp"] + confusion["fp"]
            precision = confusion["tp"] / flagged if flagged else 0.0
            recall = confusion["tp"] / summary["hallucinated"] if summary["hallucinated"] else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            rebuilt = {"precision": precision, "recall": recall, "f1": f1}
            if saved["n"] != summary["answers"] or saved["n_hallucinated"] != summary["hallucinated"] or any(
                    abs(rebuilt[name] - saved["response"][name]) > 1e-12 for name in rebuilt):
                raise ValueError(f"{detector} {scope}: rebuilt {rebuilt} differs from saved {saved['response']}")

    # the same number of fixes and new errors from every task, drawn with a fixed seed from answers sorted by id
    samples_by_id = {x["id"]: x for x in samples}
    rng = random.Random(SELECTION_SEED)
    examples = []
    for task in TASKS:
        for change in CHANGES:
            group = sorted((d for d in decisions if d["task"] == task and d["change"] == change),
                           key=lambda d: d["id"])
            for decision in rng.sample(group, min(EXAMPLES_PER_GROUP, len(group))):
                sample = samples_by_id[decision["id"]]
                answer = sample["answer"]
                example = {
                    "id": sample["id"],
                    "source_id": sample["source_id"],
                    "task": task,
                    "model": sample["model"],
                    "change": change,
                    "prompt": sample["prompt"],
                    "answer": answer,
                    "gold_spans": [{"label": span["label"], "text": answer[span["start"]:span["end"]],
                                    "start": span["start"], "end": span["end"]} for span in sample["labels"]],
                }
                for detector, info in detectors.items():
                    spans = predicted_spans(info["preds"][sample["id"]], info["threshold"])
                    example[detector] = {
                        "score": decision[f"{detector}_score"],
                        "threshold": info["threshold"],
                        "flagged": decision[f"{detector}_flagged"],
                        "predicted_spans": [{"text": answer[start:end], "start": start, "end": end}
                                            for start, end in spans],
                    }
                examples.append(example)

    output = {
        "split": "test",
        "standard": {"predictions": args.standard_dir, "threshold": detectors["standard"]["threshold"]},
        "poe": {"predictions": args.poe_dir, "threshold": detectors["poe"]["threshold"]},
        "counts": counts,
        "example_selection": f"up to {EXAMPLES_PER_GROUP} per task and change, random.Random({SELECTION_SEED}) "
                             f"over answers sorted by id",
        "examples": examples,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Standard threshold {detectors['standard']['threshold']}, PoE threshold {detectors['poe']['threshold']}; "
          f"confusion matrices match the saved results")
    print(f"\n{'scope':10s} {'answers':>7s} {'agree':>6s} {'disagree':>8s} {'both wrong':>10s}")
    for scope, summary in counts.items():
        print(f"{scope:10s} {summary['answers']:>7d} {summary['agree']:>6d} {summary['disagree']:>8d} "
              f"{summary['both_wrong']:>10d}")

    def share(count, total):
        return f"{count}/{total} ({100 * count / total:.1f}%)" if total else f"{count}/0"

    print("\nFalse positives (faithful answers flagged)")
    print(f"{'scope':10s} {'standard':>18s} {'PoE fixes':>18s} {'new in PoE':>18s} {'PoE':>18s}")
    for scope, summary in counts.items():
        standard, poe = summary["standard_confusion"], summary["poe_confusion"]
        print(f"{scope:10s} {share(standard['fp'], summary['faithful']):>18s} "
              f"{share(summary['poe_fixes_false_positive'], standard['fp']):>18s} "
              f"{share(summary['poe_new_false_positive'], standard['tn']):>18s} "
              f"{share(poe['fp'], summary['faithful']):>18s}")

    print("\nFalse negatives (hallucinated answers missed)")
    print(f"{'scope':10s} {'standard':>18s} {'PoE fixes':>18s} {'new in PoE':>18s} {'PoE':>18s}")
    for scope, summary in counts.items():
        standard, poe = summary["standard_confusion"], summary["poe_confusion"]
        print(f"{scope:10s} {share(standard['fn'], summary['hallucinated']):>18s} "
              f"{share(summary['poe_fixes_false_negative'], standard['fn']):>18s} "
              f"{share(summary['poe_new_false_negative'], standard['tp']):>18s} "
              f"{share(poe['fn'], summary['hallucinated']):>18s}")

    print(f"\n{len(examples)} examples for inspection:")
    for example in examples:
        print(f"  {example['task']:9s} {example['change']:26s} id {example['id']:>6s}  "
              f"standard {example['standard']['score']:.3f}  PoE {example['poe']['score']:.3f}")
    print(f"\nSaved {output_path}")


if __name__ == "__main__":
    main()
