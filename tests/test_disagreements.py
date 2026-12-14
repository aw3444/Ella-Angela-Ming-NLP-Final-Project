import json
import random
import sys

import pytest

import scripts.analyze_disagreements
from data.evaluate import TASKS, evaluate

STANDARD_THRESHOLD = 0.3
POE_THRESHOLD = 0.85

# id: (task, hallucinated, standard score, PoE score, expected change); the answer is "aa bb" and only
# its first token carries the score, so a flagged answer's predicted span is "aa"
ANSWERS = {
    "a": ("QA", False, 0.5, 0.5, "poe_fixes_false_positive"),
    "b": ("QA", True, 0.2, 0.9, "poe_fixes_false_negative"),
    "c": ("Summary", False, 0.1, 0.9, "poe_new_false_positive"),
    "d": ("Summary", True, 0.9, 0.85, "poe_new_false_negative"),  # 0.85 is not above PoE's threshold
    "e": ("Data2txt", True, 0.3, 0.2, None),  # both miss it: 0.3 is not above the standard threshold
    "f": ("Data2txt", False, 0.1, 0.1, None),
    "g": ("Data2txt", True, 0.95, 0.95, None),
    "h": ("QA", False, 0.6, 0.95, None),  # both flag a faithful answer
}


def make_sample(answer_id, task, hallucinated):
    labels = [{"start": 0, "end": 2, "label": "Evident Conflict"}] if hallucinated else []
    return {"id": answer_id, "source_id": f"s-{answer_id}", "task_type": task, "model": "gpt-4-0613",
            "prompt": f"prompt {answer_id}", "answer": "aa bb", "labels": labels, "split": "test"}


def make_samples():
    return [make_sample(answer_id, task, hallucinated) for answer_id, (task, hallucinated, _, _, _) in ANSWERS.items()]


def run_analysis(tmp_path, monkeypatch, samples, standard_scores, poe_scores):
    data_path = tmp_path / "ragtruth_data.json"
    data_path.write_text(json.dumps(samples))
    for name, scores, threshold in [("standard", standard_scores, STANDARD_THRESHOLD),
                                    ("poe", poe_scores, POE_THRESHOLD)]:
        preds = {answer_id: {"token_probs": [score, 0.0], "offsets": [[0, 2], [3, 5]]}
                 for answer_id, score in scores.items()}
        directory = tmp_path / name
        directory.mkdir(exist_ok=True)
        (directory / "test_preds.json").write_text(json.dumps(preds))
        (directory / "test_results.json").write_text(json.dumps(evaluate(samples, preds, threshold)))

    output_path = tmp_path / "disagreements.json"
    monkeypatch.setattr(sys, "argv", [
        "analyze_disagreements", "--data", str(data_path), "--standard_dir", str(tmp_path / "standard"),
        "--poe_dir", str(tmp_path / "poe"), "--output", str(output_path),
    ])
    scripts.analyze_disagreements.main()
    return json.loads(output_path.read_text())


def test_changes_and_counts_use_each_detectors_threshold(tmp_path, monkeypatch):
    samples = make_samples()
    standard_scores = {answer_id: values[2] for answer_id, values in ANSWERS.items()}
    poe_scores = {answer_id: values[3] for answer_id, values in ANSWERS.items()}

    output = run_analysis(tmp_path, monkeypatch, samples, standard_scores, poe_scores)

    overall = output["counts"]["ALL"]
    assert (overall["answers"], overall["hallucinated"], overall["faithful"]) == (8, 4, 4)
    assert (overall["agree"], overall["disagree"], overall["both_correct"], overall["both_wrong"]) == (4, 4, 2, 2)
    assert overall["standard_confusion"] == {"tp": 2, "fp": 2, "fn": 2, "tn": 2}  # tp d, g; fp a, h; fn b, e
    assert overall["poe_confusion"] == {"tp": 2, "fp": 2, "fn": 2, "tn": 2}  # tp b, g; fp c, h; fn d, e
    for change in scripts.analyze_disagreements.CHANGES:
        assert overall[change] == 1

    qa = output["counts"]["QA"]
    assert (qa["poe_fixes_false_positive"], qa["poe_fixes_false_negative"], qa["both_wrong"]) == (1, 1, 1)
    assert output["counts"]["Data2txt"]["disagree"] == 0

    # every disagreement is a one-member group here, so each becomes an example
    examples = {example["id"]: example for example in output["examples"]}
    assert {answer_id: example["change"] for answer_id, example in examples.items()} == {
        answer_id: values[4] for answer_id, values in ANSWERS.items() if values[4] is not None}
    example = examples["a"]
    assert example["prompt"] == "prompt a" and example["answer"] == "aa bb" and example["gold_spans"] == []
    assert example["standard"] == {"score": 0.5, "threshold": STANDARD_THRESHOLD, "flagged": True,
                                   "predicted_spans": [{"text": "aa", "start": 0, "end": 2}]}
    assert example["poe"]["flagged"] is False and example["poe"]["predicted_spans"] == []


def test_inputs_must_match_the_saved_results_and_cover_every_answer(tmp_path, monkeypatch):
    samples = make_samples()
    standard_scores = {answer_id: values[2] for answer_id, values in ANSWERS.items()}
    poe_scores = {answer_id: values[3] for answer_id, values in ANSWERS.items()}
    run_analysis(tmp_path, monkeypatch, samples, standard_scores, poe_scores)

    # predictions that no longer reproduce the saved metrics
    standard_preds_path = tmp_path / "standard" / "test_preds.json"
    standard_preds = json.loads(standard_preds_path.read_text())
    standard_preds["f"]["token_probs"] = [0.9, 0.0]
    standard_preds_path.write_text(json.dumps(standard_preds))
    with pytest.raises(ValueError, match="differs from saved"):
        scripts.analyze_disagreements.main()

    # a test answer without a prediction
    del standard_preds["f"]
    standard_preds_path.write_text(json.dumps(standard_preds))
    with pytest.raises(ValueError, match="1 test answers have no prediction"):
        scripts.analyze_disagreements.main()


def test_example_selection_is_balanced_and_reproducible(tmp_path, monkeypatch):
    rng = random.Random(0)
    samples = [make_sample(f"{task}-{i}", task, rng.random() < 0.5) for task in TASKS for i in range(40)]
    standard_scores = {x["id"]: rng.random() for x in samples}
    poe_scores = {x["id"]: rng.random() for x in samples}

    output = run_analysis(tmp_path, monkeypatch, samples, standard_scores, poe_scores)
    # the order of the answers in the data file does not change the selection
    reversed_order = run_analysis(tmp_path, monkeypatch, samples[::-1], standard_scores, poe_scores)
    assert output["examples"] == reversed_order["examples"]

    # two examples from every group that has them, so fixes and new errors are drawn alike
    groups = [(example["task"], example["change"]) for example in output["examples"]]
    group_sizes = [output["counts"][task][change] for task in TASKS for change in scripts.analyze_disagreements.CHANGES]
    assert max(group_sizes) > 2
    for task in TASKS:
        for change in scripts.analyze_disagreements.CHANGES:
            assert groups.count((task, change)) == min(2, output["counts"][task][change])
