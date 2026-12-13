import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import DataCollatorForTokenClassification, PreTrainedTokenizerFast

from data.data_utils import encode_example
from scripts.train_standard import estimate_token_priors, load_dataset
from src.models.task_only import TaskOnlyBaseline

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
