"""Convert RAGognize (test split) into the same record format as ragtruth_data.json.

Each RAGognize row is one question with retrieved Wikipedia passages and answers
from four models. Every model answer becomes one record, so the existing
scripts/evaluate_model.py can score it unchanged.

Usage (run from the repository root):

    # 1. Look at the structure of one row first:
    python -m data.prepare_ragognize --inspect

    # 2. Convert. --max_prompts keeps a fixed random subset of questions
    #    (each question has up to 4 answers), so evaluation fits in the time we have.
    python -m data.prepare_ragognize --max_prompts 250

Output: data/processed/ragognize_data.json and ragognize_stats.json
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

from data.prepare_ragtruth import check_samples, compute_stats

SEED = 42

NUMBER_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
}

# Possible names for the answer text inside each model's response entry.
ANSWER_KEYS = ("response", "text", "answer", "output", "content", "generated_text")


def passage_text(doc):
    """A retrieved document may be stored as a string or as a dict."""
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        for key in ("text", "content", "document", "passage", "body"):
            if isinstance(doc.get(key), str):
                title = doc.get("title")
                return f"{title}: {doc[key]}" if isinstance(title, str) else doc[key]
    raise ValueError(f"Unrecognized document format: {str(doc)[:200]}")


def build_prompt(question, documents):
    """Same wording as RAGTruth's QA prompts, which our detectors were trained on."""
    passages = [passage_text(d) for d in documents]
    count = NUMBER_WORDS.get(len(passages), str(len(passages)))
    noun = "passage" if len(passages) == 1 else "passages"
    body = "\n\n".join(f"passage {i}:{p}" for i, p in enumerate(passages, 1))
    return (
        "Briefly answer the following question:\n"
        f"{question}\n"
        f"Bear in mind that your response should be strictly based on the following {count} {noun}:\n"
        f"{body}\n\n"
        "In case the passages do not contain the necessary information to answer the question, "
        'please reply with: "Unable to answer based on given passages."\n'
        "output:"
    )


def answer_text(entry):
    if isinstance(entry, str):
        return entry
    for key in ANSWER_KEYS:
        if isinstance(entry.get(key), str):
            return entry[key]
    raise KeyError(f"No answer text found; keys are {sorted(entry)}")


def spans(entry, answer, counts):
    """Character spans of hallucinated text, checked against the answer."""
    labels = []
    for h in entry.get("hallucinations") or []:
        if h.get("valid") is False:
            counts["invalid_skipped"] += 1
            continue
        start, end = h.get("start"), h.get("end")
        text = h.get("text")
        # If the offsets don't match the quoted text, try to find the text in the answer.
        if text and (start is None or answer[start:end] != text):
            pos = answer.find(text)
            if pos < 0:
                counts["span_not_found"] += 1
                continue
            counts["span_relocated"] += 1
            start, end = pos, pos + len(text)
        if start is None or end is None or not 0 <= start < end <= len(answer):
            counts["span_out_of_range"] += 1
            continue
        labels.append({"start": int(start), "end": int(end), "label": "RAGognize"})
    return labels


def convert(rows, counts):
    samples = []
    for row in rows:
        idx = row["user_prompt_index"]
        prompt = build_prompt(row["user_prompt"], row["documents"])
        for model, entry in sorted(row["responses"].items()):
            if model == "golden_answer":  # reference answer, not a model output
                continue
            try:
                answer = answer_text(entry)
            except KeyError as e:
                counts["no_answer_text"] += 1
                if counts["no_answer_text"] == 1:
                    print(f"Warning: {e}")
                continue
            if not answer.strip():
                counts["empty_answer"] += 1
                continue
            labels = spans(entry, answer, counts) if isinstance(entry, dict) else []
            samples.append({
                "id": f"ragognize-{idx}-{model}",
                "source_id": f"ragognize-{idx}",
                "prompt": prompt,
                "answer": answer,
                "labels": labels,
                "split": "test",
                "task_type": "QA",
                "model": model,
                "quality": "good",
                "answerable": row.get("answerable"),
            })
    return samples


def inspect(row):
    def shape(v, depth=0):
        pad = "  " * depth
        if isinstance(v, dict):
            for k, x in v.items():
                print(f"{pad}{k}: {type(x).__name__}")
                if depth < 3:
                    shape(x, depth + 1)
        elif isinstance(v, list) and v:
            print(f"{pad}[list of {len(v)}; first item is {type(v[0]).__name__}]")
            if depth < 3:
                shape(v[0], depth + 1)
        elif isinstance(v, str):
            print(f"{pad}{v[:120]!r}")
    shape(dict(row))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--max_prompts", type=int, default=None,
                        help="keep a fixed random subset of questions (seeded)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output_dir", default="data/processed")
    parser.add_argument("--inspect", action="store_true", help="print one row's structure and exit")
    args = parser.parse_args()

    rows = load_dataset("F4biian/RAGognize", split=args.split)

    if args.inspect:
        inspect(rows[0])
        return

    rows = list(rows)
    if args.max_prompts is not None and args.max_prompts < len(rows):
        rows = random.Random(args.seed).sample(rows, args.max_prompts)

    counts = {k: 0 for k in ("invalid_skipped", "span_relocated", "span_not_found",
                             "span_out_of_range", "no_answer_text", "empty_answer")}
    samples = convert(rows, counts)
    if not samples:
        raise SystemExit("No answers converted. Run with --inspect and check the field names.")

    check_samples(samples)
    stats = compute_stats(samples)
    stats["conversion"] = {"questions": len(rows), "answers": len(samples),
                           "seed": args.seed, **counts}

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ragognize_data.json").write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")
    (out / "ragognize_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    n_hal = sum(bool(x["labels"]) for x in samples)
    print(f"Questions: {len(rows)}   Answers: {len(samples)}   "
          f"With a hallucination: {n_hal} ({n_hal / len(samples):.1%})")
    print("Checks:", counts)


if __name__ == "__main__":
    main()
