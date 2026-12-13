import json
import sys
from functools import partial

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    ModernBertConfig,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
)

import scripts.evaluate_model
import scripts.train_standard
import src.train
from data.data_utils import encode_example
from scripts.train_standard import estimate_token_priors, load_dataset
from src.metrics import compute_metrics
from src.models.poe_loss import poe_loss
from src.models.task_only import TaskOnlyBaseline
from src.train import PoETrainer, train_standard_detector

# every answer is "aa bb cc dd" (4 tokens); the prompt's task word and length differ by task
TASK_PROMPTS = {"QA": "question", "Summary": "article article", "Data2txt": "table table table"}
FIRST_WORDS = {1: [{"start": 0, "end": 2, "label": "Evident Conflict"}],
               2: [{"start": 0, "end": 5, "label": "Evident Conflict"}],
               3: [{"start": 0, "end": 8, "label": "Evident Baseless Info"}],
               4: [{"start": 0, "end": 11, "label": "Evident Baseless Info"}]}

# training token priors: QA 2 of 12 tokens, Summary 1 of 8, Data2txt 4 of 8
EXPECTED_PRIORS = {"QA": 1 / 6, "Summary": 1 / 8, "Data2txt": 1 / 2}


def make_samples():
    # (split, task, hallucinated words); dev and test answers are fully hallucinated,
    # so including them would raise every prior
    rows = [
        ("train", "QA", 2), ("train", "QA", 0), ("train", "Summary", 1), ("train", "Data2txt", 3),
        ("train", "QA", 0), ("train", "Summary", 0), ("train", "Data2txt", 1),
        ("dev", "QA", 4), ("dev", "Summary", 4), ("dev", "Data2txt", 4),
        ("test", "QA", 4), ("test", "Summary", 4), ("test", "Data2txt", 4),
    ]
    return [
        {"id": f"{split}-{i}", "source_id": f"s{i}", "task_type": task, "model": "gpt-4-0613",
         "prompt": TASK_PROMPTS[task], "answer": "aa bb cc dd",
         "labels": FIRST_WORDS.get(hallucinated_words, []), "split": split}
        for i, (split, task, hallucinated_words) in enumerate(rows)
    ]


def make_tokenizer():
    # one token per word with ModernBERT's input layout and a pad token, so nothing is downloaded
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "question", "article", "table", "aa", "bb", "cc", "dd"]
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]")


# input_ids[1] is the prompt's first word, which identifies the task
TASK_BY_WORD_ID = {4: "QA", 5: "Summary", 6: "Data2txt"}


@pytest.fixture
def data_path(tmp_path):
    path = tmp_path / "ragtruth_data.json"
    path.write_text(json.dumps(make_samples()))
    return str(path)


def test_priors_come_from_the_full_training_split(data_path):
    priors = estimate_token_priors(data_path, make_tokenizer())
    assert priors == pytest.approx(EXPECTED_PRIORS)

    # the fixture can tell: counting dev and test answers too would change every prior
    all_split_priors = TaskOnlyBaseline().fit(make_samples(), make_tokenizer()).token_rates
    assert all(all_split_priors[task] > priors[task] for task in priors)


def test_smoke_limit_keeps_full_split_priors(data_path):
    tokenizer = make_tokenizer()
    priors = estimate_token_priors(data_path, tokenizer)
    rows = load_dataset(data_path, "train", tokenizer, limit=2, token_priors=priors)

    # the first two training answers are QA; on their own they would give a QA prior of 2/8
    assert rows["bias_probability"] == pytest.approx([1 / 6, 1 / 6])


def test_each_training_example_gets_its_task_prior(data_path):
    tokenizer = make_tokenizer()
    poe_rows = load_dataset(data_path, "train", tokenizer, token_priors=EXPECTED_PRIORS)
    train_tasks = [x["task_type"] for x in make_samples() if x["split"] == "train"]

    # one scalar per answer, in the same order as the answers
    assert poe_rows["bias_probability"] == [EXPECTED_PRIORS[task] for task in train_tasks]

    # inputs and labels are exactly the standard ones
    standard_rows = load_dataset(data_path, "train", tokenizer)
    assert poe_rows.column_names == standard_rows.column_names + ["bias_probability"]
    for column in standard_rows.column_names:
        assert poe_rows[column] == standard_rows[column]


def test_only_training_examples_get_priors(data_path):
    tokenizer = make_tokenizer()
    dev_rows = load_dataset(data_path, "dev", tokenizer)
    assert "bias_probability" not in dev_rows.column_names

    with pytest.raises(ValueError, match="only attached to training examples"):
        load_dataset(data_path, "dev", tokenizer, token_priors=EXPECTED_PRIORS)


def test_task_without_a_prior_is_rejected(data_path):
    priors_without_data2txt = {"QA": 1 / 6, "Summary": 1 / 8}
    with pytest.raises(ValueError, match="Data2txt"):
        load_dataset(data_path, "train", make_tokenizer(), token_priors=priors_without_data2txt)


def test_priors_stay_with_their_examples_through_shuffling_and_batching(data_path):
    tokenizer = make_tokenizer()
    rows = load_dataset(data_path, "train", tokenizer, token_priors=EXPECTED_PRIORS)
    shuffled_rows = rows.shuffle(seed=0)
    shuffled_tasks = [TASK_BY_WORD_ID[row["input_ids"][1]] for row in shuffled_rows]
    assert shuffled_tasks != [TASK_BY_WORD_ID[row["input_ids"][1]] for row in rows]

    # the stock collator batches the scalar as a float tensor in row order
    features = [shuffled_rows[i] for i in range(4)]
    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    batch = collator(features)
    assert batch["bias_probability"].dtype == torch.float32
    batch_tasks = [TASK_BY_WORD_ID[int(input_ids[1])] for input_ids in batch["input_ids"]]
    expected_bias = torch.tensor([EXPECTED_PRIORS[task] for task in batch_tasks])
    torch.testing.assert_close(batch["bias_probability"], expected_bias)

    # the extra field does not change padding: same tensors as without it, padded labels ignored
    standard_features = [{key: value for key, value in row.items() if key != "bias_probability"}
                         for row in features]
    standard_batch = collator(standard_features)
    assert set(batch) == set(standard_batch) | {"bias_probability"}
    for key in standard_batch:
        assert torch.equal(batch[key], standard_batch[key])
    padded = batch["attention_mask"] == 0
    assert padded.any() and (batch["labels"][padded] == -100).all()


def test_non_poe_datasets_are_unchanged(data_path):
    # standard, rebalanced and size-matched use answer_only=False; the answer-only baseline uses True
    tokenizer = make_tokenizer()
    train_samples = [x for x in make_samples() if x["split"] == "train"]
    for answer_only in [False, True]:
        rows = load_dataset(data_path, "train", tokenizer, answer_only=answer_only)
        assert rows.column_names == ["input_ids", "attention_mask", "labels"]
        for row, sample in zip(rows, train_samples):
            encoding = encode_example(tokenizer, sample["prompt"], sample["answer"], sample["labels"],
                                      answer_only=answer_only)
            assert row == {key: encoding[key] for key in ["input_ids", "attention_mask", "labels"]}


# trainer integration: a tiny random ModernBERT stands in for ModernBERT-base

def make_model():
    torch.manual_seed(0)
    config = ModernBertConfig(
        vocab_size=11, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        pad_token_id=0, cls_token_id=2, sep_token_id=3, bos_token_id=2, eos_token_id=3, num_labels=2,
    )
    return AutoModelForTokenClassification.from_config(config)


def make_trainer(trainer_class, model, output_dir, **trainer_kwargs):
    # same column rule as train_standard_detector: only PoE keeps bias_probability;
    # always on the CPU, so the tensors built here match the model's device
    args = TrainingArguments(output_dir=str(output_dir), report_to="none", use_cpu=True,
                             remove_unused_columns=trainer_class is Trainer)
    collator = DataCollatorForTokenClassification(tokenizer=make_tokenizer())
    return trainer_class(model=model, args=args, data_collator=collator, **trainer_kwargs)


def make_training_batch(data_path):
    # one QA, one Summary and one Data2txt answer, padded by the stock collator
    tokenizer = make_tokenizer()
    rows = load_dataset(data_path, "train", tokenizer, token_priors=EXPECTED_PRIORS)
    return DataCollatorForTokenClassification(tokenizer=tokenizer)([rows[i] for i in [0, 2, 3]])


@pytest.fixture
def tiny_detector(monkeypatch):
    # train_standard_detector and main() load ModernBERT-base by name; use the fixtures instead,
    # and train on the CPU even where CUDA or MPS is available
    tokenizer = make_tokenizer()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(src.train, "build_standard_detector", lambda model_name: make_model())
    monkeypatch.setattr(src.train, "TrainingArguments", partial(TrainingArguments, use_cpu=True))
    return tokenizer


def test_training_loss_is_poe_and_the_prior_never_reaches_the_model(data_path, tmp_path):
    model = make_model()
    trainer = make_trainer(PoETrainer, model, tmp_path)
    batch = make_training_batch(data_path)
    batch["bias_probability"].requires_grad_()

    # record which inputs the model's forward receives
    received_inputs = []
    original_forward = model.forward
    def recording_forward(**inputs):
        received_inputs.append(sorted(inputs))
        return original_forward(**inputs)
    model.forward = recording_forward

    model.train()
    loss = trainer.compute_loss(model, batch)
    loss.backward()

    # one forward pass with model inputs only: no prior, and no labels for a second loss
    assert received_inputs == [["attention_mask", "input_ids"]]

    # the training loss is poe_loss on the detector's logits with each answer's prior
    with torch.no_grad():
        logits = original_forward(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    torch.testing.assert_close(loss, poe_loss(logits, batch["labels"], batch["bias_probability"]))

    # gradients reach the detector but not the fixed prior
    assert batch["bias_probability"].grad is None
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


def test_dev_evaluation_uses_the_detector_alone(data_path, tmp_path):
    dev_rows = load_dataset(data_path, "dev", make_tokenizer())
    model = make_model()
    standard = make_trainer(Trainer, model, tmp_path / "standard",
                            eval_dataset=dev_rows, compute_metrics=compute_metrics)
    poe = make_trainer(PoETrainer, model, tmp_path / "poe",
                       eval_dataset=dev_rows, compute_metrics=compute_metrics)

    # same dev cross-entropy and token metrics, so checkpoint selection is unchanged
    standard_metrics = standard.evaluate()
    poe_metrics = poe.evaluate()
    for name in ["eval_loss", "eval_precision", "eval_recall", "eval_f1"]:
        assert poe_metrics[name] == pytest.approx(standard_metrics[name])

    # same unadjusted logits
    standard_logits = torch.tensor(standard.predict(dev_rows).predictions)
    poe_logits = torch.tensor(poe.predict(dev_rows).predictions)
    torch.testing.assert_close(poe_logits, standard_logits)

    # the prior is ignored outside training even when a batch carries one
    batch = make_training_batch(data_path)
    model.eval()
    with torch.no_grad():
        eval_loss, outputs = poe.compute_loss(model, batch, return_outputs=True)
        plain = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
    torch.testing.assert_close(eval_loss, plain.loss)
    torch.testing.assert_close(outputs.logits, plain.logits)


def test_training_batch_without_priors_fails_clearly(data_path, tmp_path):
    tokenizer = make_tokenizer()
    rows = load_dataset(data_path, "train", tokenizer)
    batch = DataCollatorForTokenClassification(tokenizer=tokenizer)([rows[0], rows[1]])
    model = make_model()
    trainer = make_trainer(PoETrainer, model, tmp_path)

    model.train()
    with pytest.raises(ValueError, match="no bias_probability"):
        trainer.compute_loss(model, batch)


def test_neutral_prior_trains_exactly_like_standard(data_path, tmp_path, tiny_detector):
    # b = 0.5 adds nothing, so a full run (2 optimizer steps, each accumulating 4 micro-batches)
    # must log the same losses and gradient norms and end with the same weights
    tokenizer = tiny_detector
    neutral_priors = {task: 0.5 for task in TASK_PROMPTS}
    dev_rows = load_dataset(data_path, "dev", tokenizer)
    trainers = {}
    for poe in [False, True]:
        train_rows = load_dataset(data_path, "train", tokenizer, token_priors=neutral_priors if poe else None)
        trainers[poe] = train_standard_detector(train_rows, dev_rows, max_steps=2, batch_size=1,
                                                output_dir=str(tmp_path / f"poe_{poe}"), poe=poe)
    standard, poe = trainers[False], trainers[True]

    assert type(standard) is Trainer and standard.args.remove_unused_columns
    assert type(poe) is PoETrainer and not poe.args.remove_unused_columns
    assert standard.args.gradient_accumulation_steps == poe.args.gradient_accumulation_steps == 4
    assert standard.state.global_step == poe.state.global_step == 2

    # logged training loss (after the Trainer's accumulation scaling), gradient norms and dev metrics
    def logged_values(trainer):
        names = ["loss", "grad_norm", "train_loss", "eval_loss", "eval_f1"]
        return [log[name] for log in trainer.state.log_history for name in names if name in log]
    assert len(logged_values(poe)) > 0
    assert logged_values(poe) == pytest.approx(logged_values(standard))

    # same weights after the updates, and the updates did change the weights
    initial_parameters = dict(make_model().named_parameters())
    weights_changed = False
    for (name, standard_parameter), (_, poe_parameter) in zip(standard.model.named_parameters(),
                                                              poe.model.named_parameters()):
        torch.testing.assert_close(poe_parameter, standard_parameter)
        weights_changed = weights_changed or not torch.equal(standard_parameter, initial_parameters[name])
    assert weights_changed


def run_training_script(data_path, monkeypatch, arguments):
    # record the labels and priors of every batch the PoE loss sees
    poe_calls = []
    def recording_poe_loss(logits, labels, bias_probabilities):
        poe_calls.append((labels.tolist(), bias_probabilities.tolist()))
        return poe_loss(logits, labels, bias_probabilities)
    monkeypatch.setattr(src.train, "poe_loss", recording_poe_loss)

    monkeypatch.setattr(sys, "argv", ["train_standard", "--data", data_path, "--max_steps", "2", *arguments])
    scripts.train_standard.main()
    return poe_calls


def test_poe_training_script_end_to_end(data_path, tmp_path, tiny_detector, monkeypatch):
    output_dir = tmp_path / "smoke" / "poe"
    poe_calls = run_training_script(data_path, monkeypatch, [
        "--experiment", "poe", "--train_limit", "5", "--batch_size", "2", "--output_dir", str(output_dir),
    ])

    # priors from the full training split; the 5 kept answers alone would give Summary 1/4, Data2txt 3/4
    summary = json.loads((output_dir / "training_summary.json").read_text())
    assert summary["token_priors"] == pytest.approx(EXPECTED_PRIORS)

    # every answer in every training batch carried its own task's prior;
    # the number of leading -100 labels ([CLS], prompt words, [SEP]) identifies the task
    task_by_leading_ignored = {3: "QA", 4: "Summary", 5: "Data2txt"}
    seen_tasks = set()
    for labels, bias_probabilities in poe_calls:
        for answer_labels, bias_probability in zip(labels, bias_probabilities):
            leading_ignored = next(i for i, label in enumerate(answer_labels) if label != -100)
            task = task_by_leading_ignored[leading_ignored]
            seen_tasks.add(task)
            assert bias_probability == pytest.approx(EXPECTED_PRIORS[task])
    assert seen_tasks == {"QA", "Summary", "Data2txt"}

    # the saved detector is a plain token classifier that the existing evaluation script runs without priors
    detector = AutoModelForTokenClassification.from_pretrained(output_dir / "final")
    assert type(detector).__name__ == "ModernBertForTokenClassification"

    # evaluate_model picks CUDA or MPS when available; keep this check on the CPU too
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    results_dir = tmp_path / "smoke" / "results"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_model", "--model_path", str(output_dir / "final"), "--data", data_path,
        "--split", "test", "--tune_on_dev", "--output_dir", str(results_dir),
    ])
    scripts.evaluate_model.main()
    predictions = json.loads((results_dir / "test_preds.json").read_text())
    results = json.loads((results_dir / "test_results.json").read_text())
    assert set(predictions) == {x["id"] for x in make_samples() if x["split"] == "test"}
    assert all(0 <= p <= 1 for prediction in predictions.values() for p in prediction["token_probs"])
    assert 0.05 <= results["threshold"] <= 0.95


def test_standard_training_script_is_unchanged(data_path, tmp_path, tiny_detector, monkeypatch):
    # no --output_dir: the default checkpoints/<experiment>/seed_<seed> layout
    monkeypatch.chdir(tmp_path)
    poe_calls = run_training_script(data_path, monkeypatch, ["--experiment", "standard", "--batch_size", "2"])

    output_dir = tmp_path / "checkpoints" / "standard" / "seed_123"
    assert poe_calls == []
    summary = json.loads((output_dir / "training_summary.json").read_text())
    assert set(summary) == {"experiment", "data", "seed", "answer_only", "best_checkpoint", "best_metric",
                            "global_step"}
    assert (output_dir / "final" / "config.json").exists()
