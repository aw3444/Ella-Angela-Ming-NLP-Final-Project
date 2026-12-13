import json
import random
import sys
from pathlib import Path

import pytest

import scripts.analyze_cross_task
from data.evaluate import TASKS, evaluate
from scripts.analyze_cross_task import DETECTORS, cross_task_auroc
from src.models.task_only import TaskOnlyBaseline

SPAN = [{"start": 0, "end": 2, "label": "Evident Conflict"}]


def make_answer(answer_id, task, hallucinated, split="test"):
    return {"id": answer_id, "task_type": task, "answer": "aa bb", "labels": SPAN if hallucinated else [],
            "split": split}


def make_predictions(scores):
    # token-level predictions whose highest token probability is the intended response score
    return {answer_id: {"token_probs": [score / 2, score], "offsets": [[0, 2], [3, 5]]}
            for answer_id, score in scores.items()}


def test_matrix_orientation_and_hand_computed_cells():
    # (task, hallucinated, score); each cell is the share of (hallucinated, faithful) pairs ranked correctly
    answers = [
        ("QA", True, 0.9), ("QA", True, 0.6), ("QA", False, 0.5), ("QA", False, 0.1),
        ("Summary", True, 0.3), ("Summary", True, 0.2), ("Summary", False, 0.4), ("Summary", False, 0.35),
        ("Data2txt", True, 0.8), ("Data2txt", True, 0.7), ("Data2txt", False, 0.95), ("Data2txt", False, 0.65),
    ]
    samples = [make_answer(f"a{i}", task, hallucinated) for i, (task, hallucinated, _) in enumerate(answers)]
    preds = make_predictions({f"a{i}": score for i, (_, _, score) in enumerate(answers)})

    matrix = cross_task_auroc(samples, preds)

    # rows hold the hallucinated answers, columns the faithful ones, so the matrix is not symmetric:
    # hallucinated QA beats faithful Summary in 4/4 pairs, hallucinated Summary beats faithful QA in 2/4
    assert matrix["QA"] == pytest.approx({"QA": 1.0, "Summary": 1.0, "Data2txt": 0.25})
    assert matrix["Summary"] == pytest.approx({"QA": 0.5, "Summary": 0.0, "Data2txt": 0.0})
    assert matrix["Data2txt"] == pytest.approx({"QA": 1.0, "Summary": 1.0, "Data2txt": 0.5})


def test_ties_count_half_and_empty_groups_are_undefined():
    # no hallucinated Summary answers and no Data2txt answers at all
    answers = [("QA", True, 0.5), ("QA", True, 0.7), ("QA", False, 0.5), ("Summary", False, 0.5)]
    samples = [make_answer(f"a{i}", task, hallucinated) for i, (task, hallucinated, _) in enumerate(answers)]
    preds = make_predictions({f"a{i}": score for i, (_, _, score) in enumerate(answers)})

    matrix = cross_task_auroc(samples, preds)

    # the tied pair (0.5 vs 0.5) counts as half: (0.5 + 1) / 2
    assert matrix["QA"]["QA"] == pytest.approx(0.75)
    assert matrix["QA"]["Summary"] == pytest.approx(0.75)
    assert matrix["QA"]["Data2txt"] is None
    assert matrix["Summary"] == {"QA": None, "Summary": None, "Data2txt": None}
    assert matrix["Data2txt"] == {"QA": None, "Summary": None, "Data2txt": None}


def test_diagonal_and_pooled_auroc_agree_with_existing_evaluation():
    # several tokens per answer and many ties, so the score must be the highest token probability, as in evaluate
    rng = random.Random(0)
    samples = [make_answer(f"{task}-{i}", task, rng.random() < 0.4) for task in TASKS for i in range(60)]
    preds = {}
    for x in samples:
        token_probs = [round(rng.random(), 1) for _ in range(rng.randint(1, 4))]
        preds[x["id"]] = {"token_probs": token_probs, "offsets": [[0, 2]] * len(token_probs)}

    matrix = cross_task_auroc(samples, preds)
    results = evaluate(samples, preds)

    for task in TASKS:
        assert matrix[task][task] == pytest.approx(results[task]["auroc"], abs=1e-12)

    # pooled AUROC is the average of the nine cells weighted by their numbers of pairs
    hallucinated_counts = {task: sum(1 for x in samples if x["task_type"] == task and x["labels"]) for task in TASKS}
    faithful_counts = {task: sum(1 for x in samples if x["task_type"] == task and not x["labels"]) for task in TASKS}
    weighted_sum = sum(hallucinated_counts[row] * faithful_counts[column] * matrix[row][column]
                       for row in TASKS for column in TASKS)
    pair_count = sum(hallucinated_counts.values()) * sum(faithful_counts.values())
    assert weighted_sum / pair_count == pytest.approx(results["ALL"]["auroc"], abs=1e-12)


def test_predictions_are_matched_by_id_and_must_cover_every_answer():
    rng = random.Random(1)
    samples = [make_answer(f"{task}-{i}", task, i % 3 == 0) for task in TASKS for i in range(9)]
    scores = {x["id"]: rng.random() for x in samples}
    matrix = cross_task_auroc(samples, make_predictions(scores))

    reordered = make_predictions(dict(reversed(list(scores.items()))) | {"dev-answer": 0.99})
    assert cross_task_auroc(samples, reordered) == matrix

    incomplete = make_predictions(scores)
    del incomplete["QA-0"]
    with pytest.raises(ValueError, match="1 answers have no prediction"):
        cross_task_auroc(samples, incomplete)


def test_task_only_matrix_follows_its_training_rates():
    # training response rates: Data2txt 3/4 > QA 2/4 > Summary 1/4
    train = [make_answer(f"train-{task}-{i}", task, i < hallucinated_count, split="train")
             for task, hallucinated_count in [("QA", 2), ("Summary", 1), ("Data2txt", 3)] for i in range(4)]
    test = [make_answer(f"test-{task}-{i}", task, i % 2 == 0) for task in TASKS for i in range(4)]
    preds = TaskOnlyBaseline().fit(train).predict(test)

    matrix = cross_task_auroc(test, preds)

    # every answer of a task gets that task's rate, so a cell is 1 when the row task's rate is higher,
    # 0 when it is lower and 0.5 on the diagonal, where all scores tie
    assert matrix == {
        "QA": {"QA": 0.5, "Summary": 1.0, "Data2txt": 0.0},
        "Summary": {"QA": 0.0, "Summary": 0.5, "Data2txt": 0.0},
        "Data2txt": {"QA": 1.0, "Summary": 1.0, "Data2txt": 0.5},
    }


def test_script_checks_saved_results_and_skips_missing_detectors(tmp_path, monkeypatch):
    rng = random.Random(2)
    samples = [make_answer(f"{task}-{i}", task, rng.random() < 0.4) for task in TASKS for i in range(30)]
    preds = make_predictions({x["id"]: rng.random() for x in samples})

    # saved files for the standard detector only; PoE has none
    monkeypatch.chdir(tmp_path)
    preds_path, results_path = (Path(path) for path in DETECTORS["standard"])
    preds_path.parent.mkdir(parents=True)
    preds_path.write_text(json.dumps(preds))
    results_path.write_text(json.dumps(evaluate(samples, preds)))
    data_path = tmp_path / "ragtruth_data.json"
    data_path.write_text(json.dumps(samples))

    def run_script():
        monkeypatch.setattr(sys, "argv", ["analyze_cross_task", "--data", str(data_path),
                                          "--detectors", "standard", "poe", "--output", "cross_task.json"])
        scripts.analyze_cross_task.main()
        return json.loads(Path("cross_task.json").read_text())

    output = run_script()
    assert output["detectors"]["standard"]["matrix"] == cross_task_auroc(samples, preds)
    assert output["detectors"]["standard"]["pooled_auroc_from_cells"] == pytest.approx(
        evaluate(samples, preds)["ALL"]["auroc"])
    assert list(output["skipped"]) == ["poe"]

    saved_results = json.loads(results_path.read_text())
    saved_results["QA"]["auroc"] += 0.01
    results_path.write_text(json.dumps(saved_results))
    with pytest.raises(ValueError, match="QA diagonal"):
        run_script()
