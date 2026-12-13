import argparse
import json
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer

from data.data_utils import encode_example
from src.models.task_only import TaskOnlyBaseline
from src.train import MODEL_NAME, train_standard_detector

DATA_PATHS = {
    "standard": "data/processed/ragtruth_data.json",
    "answer_only": "data/processed/ragtruth_data.json",
    "rebalanced": "data/processed/ragtruth_rebalanced.json",
    "size_matched": "data/processed/ragtruth_size_matched.json",
    "poe": "data/processed/ragtruth_data.json",
}

def estimate_token_priors(data_path, tokenizer):
    # PoE bias expert: P(answer token hallucinated | task) on the full training split, counted on
    # encode_example's labels; not the response-level rates the task-only baseline predicts
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)

    train_examples = [x for x in data if x["split"] == "train"]
    task_only = TaskOnlyBaseline().fit(train_examples, tokenizer)

    return task_only.token_rates


def load_dataset(data_path, split, tokenizer, limit=None, answer_only=False, token_priors=None):
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)

    examples = [x for x in data if x["split"] == split]

    if limit is not None:
        examples = examples[:limit]

    # PoE priors go only on training examples, and every task needs its own prior
    if token_priors is not None:
        if split != "train":
            raise ValueError("PoE priors are only attached to training examples")

        unknown_tasks = {x["task_type"] for x in examples} - set(token_priors)
        if unknown_tasks:
            raise ValueError(f"No PoE prior for task types {sorted(unknown_tasks)}")

    encoded = []

    for example in examples:
        encoding = encode_example(
            tokenizer,
            example["prompt"],
            example["answer"],
            example["labels"],
            answer_only=answer_only
        )

        row = {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "labels": encoding["labels"],
        }

        # one scalar per answer, kept in the same row through shuffling and batching
        if token_priors is not None:
            row["bias_probability"] = token_priors[example["task_type"]]

        encoded.append(row)

    return Dataset.from_list(encoded)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default=None,
    )
    parser.add_argument(
        "--experiment",
        choices=DATA_PATHS.keys(),
        default="standard",
    )
    parser.add_argument("--train_limit", type=int, default=None)
    parser.add_argument("--val_limit", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--output_dir",
        default=None,
        help="defaults to checkpoints/<experiment>/seed_<seed>; use a separate directory for smoke runs",
    )

    args = parser.parse_args()
    
    if args.data is None:
        args.data = DATA_PATHS[args.experiment]

    answer_only = (args.experiment == "answer_only")
    poe = (args.experiment == "poe")

    print(f"Experiment: {args.experiment}")
    print(f"Dataset: {args.data}")
    print(f"Seed: {args.seed}")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # PoE: token-level task priors from the full training split, attached to training examples only
    token_priors = None
    if poe:
        token_priors = estimate_token_priors(args.data, tokenizer)
        print(f"PoE token priors: {token_priors}")

    train_dataset = load_dataset(
        args.data, "train", tokenizer, args.train_limit, answer_only=answer_only, token_priors=token_priors
    )
    val_dataset = load_dataset(
        args.data, "dev", tokenizer, args.val_limit, answer_only=answer_only
    )

    print(f"Train examples: {len(train_dataset)}")
    print(f"Dev examples: {len(val_dataset)}")

    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path("checkpoints") / args.experiment / f"seed_{args.seed}"

    trainer = train_standard_detector(
        train_dataset,
        val_dataset,
        max_steps=args.max_steps,
        output_dir=str(output_dir),
        batch_size=args.batch_size,
        seed=args.seed,
        poe=poe
    )
    
    history_path = output_dir / "training_history.json"

    with open(history_path, "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
        
    summary = {
        "experiment": args.experiment,
        "data": args.data,
        "seed": args.seed,
        "answer_only": answer_only,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "global_step": trainer.state.global_step,
    }

    if poe:
        summary["token_priors"] = token_priors

    with open(output_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    metrics = trainer.evaluate()
    print("Final validation metrics:", metrics)

    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))


if __name__ == "__main__":
    main()
