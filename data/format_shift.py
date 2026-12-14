
"""Generate format-shifted Data2txt test datasets."""

import argparse
import ast
import json
import random
import re
from collections import Counter
from pathlib import Path


SEED = 42
START = "Structured data:\n"
END = "\nOverview:"
JSON_CUE = " in the JSON format"

CONDITIONS = ("original", "shuffled", "instruction_control", "prose")


def extract_source(prompt):
    """Separate the instruction, source text, and suffix."""
    prefix, remainder = prompt.split(START, 1)
    source_text, suffix = remainder.rsplit(END, 1)
    source = ast.literal_eval(source_text.strip())

    if not isinstance(source, dict):
        raise ValueError("Expected a dictionary source")

    return prefix, source_text, source, suffix


def shuffle_fields(value, rng):
    """Recursively shuffle dictionary keys, preserving list order."""
    if isinstance(value, dict):
        items = list(value.items())
        rng.shuffle(items)
        return {key: shuffle_fields(val, rng) for key, val in items}

    if isinstance(value, list):
        return [shuffle_fields(item, rng) for item in value]

    return value


def readable_key(key):
    names = {
        "WiFi": "Wi-Fi",
        "RestaurantsReservations": "reservations",
        "RestaurantsTakeOut": "takeout",
        "RestaurantsGoodForGroups": "good for groups",
        "OutdoorSeating": "outdoor seating",
        "BusinessParking": "business parking",
    }

    if key in names:
        return names[key]

    return re.sub(
        r"([a-z0-9])([A-Z])", r"\1 \2", key.replace("_", " ")
    ).lower()


def render_value(value):
    if value is None:
        return "unspecified"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return value or "an empty string"
    if isinstance(value, dict) and not value:
        return "an empty dictionary"
    if isinstance(value, list) and not value:
        return "an empty list"
    return str(value)


def iter_fields(value, path=()):
    """Yield every leaf field and its full path."""
    if isinstance(value, dict) and value:
        for key, val in value.items():
            yield from iter_fields(val, path + (key,))
    elif isinstance(value, list) and value:
        for i, item in enumerate(value, start=1):
            yield from iter_fields(item, path + (i,))
    else:
        yield path, value


def render_field(path, value):
    """Render a field as a deterministic natural-language sentence."""
    v = render_value(value)

    match path:
        case ("name",):
            return f"The business is named {v}."
        case ("address",):
            return f"The street address is {v}."
        case ("city",):
            return f"The city is {v}."
        case ("state",):
            return f"The state is {v}."
        case ("categories",):
            return f"The business categories are {v}."
        case ("business_stars",):
            return f"The business star rating is {v}."
        case ("hours", day):
            return f"The hours for {day} are {v}."
        case ("attributes", "BusinessParking", key):
            return f"The availability of {readable_key(key)} parking is {v}."
        case ("attributes", "Ambience", key):
            return f"The {readable_key(key)} ambience attribute is {v}."
        case ("attributes", key):
            return f"The {readable_key(key)} attribute is {v}."
        case ("review_info", int(i), "review_stars"):
            return f"Customer review {i} has a star rating of {v}."
        case ("review_info", int(i), "review_date"):
            return f"Customer review {i} was posted on {v}."
        case ("review_info", int(i), "review_text"):
            return f"Customer review {i} reads:\n{v}"

    # Generic fallback for unexpected or nested fields.
    parts = [
        f"item {key}" if isinstance(key, int) else readable_key(key)
        for key in reversed(path)
    ]
    return f"The {' of '.join(parts)} is {v}."


def to_prose(source):
    """Convert every source field into deterministic prose."""
    sentences = []

    for path, value in iter_fields(source):
        sentence = render_field(path, value)
        assert render_value(value) in sentence, path

        # Preserve nonempty customer review text verbatim.
        if (
            len(path) == 3
            and path[0] == "review_info"
            and path[2] == "review_text"
            and isinstance(value, str)
            and value
        ):
            assert sentence == f"Customer review {path[1]} reads:\n{value}", path

        sentences.append(sentence)

    return "\n".join(sentences)


def transform_prompt(prompt, seed, source_id):
    """Generate all format conditions for one source."""
    prefix, source_text, source, suffix = extract_source(prompt)

    if prefix.count(JSON_CUE) != 1:
        raise ValueError(f"Unexpected instruction for source {source_id}")

    neutral = prefix.replace(JSON_CUE, "", 1)

    # Independent, reproducible randomization for each source.
    rng = random.Random(f"{seed}:{source_id}")
    shuffled = repr(shuffle_fields(source, rng))
    assert ast.literal_eval(shuffled) == source

    def assemble(instruction, text):
        return instruction + START + text + END + suffix

    return {
        "original": prompt,
        "shuffled": assemble(prefix, shuffled),
        "instruction_control": assemble(neutral, source_text),
        "prose": assemble(neutral, to_prose(source)),
    }


def build_datasets(samples, seed):
    """Generate paired datasets with identical answers and labels."""
    original = [
        x for x in samples
        if x["split"] == "test" and x["task_type"] == "Data2txt"
    ]

    datasets = {name: [] for name in CONDITIONS}
    cache = {}

    for sample in original:
        source_id = sample["source_id"]

        if source_id not in cache:
            cache[source_id] = transform_prompt(
                sample["prompt"], seed, source_id
            )

        prompts = cache[source_id]
        assert prompts["original"] == sample["prompt"]

        for condition in CONDITIONS:
            datasets[condition].append({
                **sample, "prompt": prompts[condition]
            })

    return datasets


def inspect_schema(samples):
    """Inspect the schema across unique sources."""
    sources = {x["source_id"]: x["prompt"] for x in samples}
    schemas, field_types = Counter(), Counter()

    for prompt in sources.values():
        _, _, source, _ = extract_source(prompt)
        schemas[tuple(sorted(source))] += 1

        for path, value in iter_fields(source):
            normalized = ".".join(
                "[]" if isinstance(key, int) else key for key in path
            )
            field_types[normalized, type(value).__name__] += 1

    print("\nTop-level schemas:")
    for schema, count in schemas.items():
        print(f"{count} sources: {schema}")

    print("\nField types:")
    for (path, value_type), count in sorted(field_types.items()):
        print(f"{path}: {value_type} ({count})")


def validate(datasets):
    """Check dataset alignment and source-level consistency."""
    original = datasets["original"]

    assert len(original) == len({x["id"] for x in original}) == 900

    counts = Counter(x["source_id"] for x in original)
    assert len(counts) == 150
    assert all(n == 6 for n in counts.values())

    for sample in original:
        assert sample["split"] == "test"
        assert sample["task_type"] == "Data2txt"

        for label in sample["labels"]:
            assert (
                0 <= label["start"] < label["end"] <= len(sample["answer"])
            ), sample["id"]

    for condition, samples in datasets.items():
        assert len(samples) == len(original)
        prompts = {}

        for a, b in zip(original, samples):
            # Only the prompt may change.
            assert {**a, "prompt": b["prompt"]} == b, b["id"]

            source_id = b["source_id"]
            assert prompts.setdefault(source_id, b["prompt"]) == b["prompt"]

            if condition == "instruction_control":
                assert b["prompt"] == a["prompt"].replace(JSON_CUE, "", 1)

            elif condition == "shuffled":
                pa, _, sa, ea = extract_source(a["prompt"])
                pb, _, sb, eb = extract_source(b["prompt"])
                assert (pa, sa, ea) == (pb, sb, eb)

            elif condition == "prose":
                prefix, _, source, suffix = extract_source(a["prompt"])
                expected = (
                    prefix.replace(JSON_CUE, "", 1)
                    + START + to_prose(source) + END + suffix
                )
                assert b["prompt"] == expected

        print(f"Validated {condition}: {len(samples)} examples")


def check_token_lengths(datasets, max_length=4096):
    """Check sequence lengths before model-side truncation."""
    import numpy as np
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    over_limit = set()

    print("\nToken length statistics:")

    for condition, samples in datasets.items():
        lengths = []

        for sample in samples:
            encoding = tokenizer(
                sample["prompt"], sample["answer"],
                truncation=False, add_special_tokens=True, verbose=False,
            )

            length = len(encoding["input_ids"])
            lengths.append(length)

            if length > max_length:
                over_limit.add(sample["id"])

        print(f"\n{condition}:")
        print(f"  Mean: {np.mean(lengths):.1f}")
        print(f"  Median: {np.median(lengths):.1f}")
        print(f"  Maximum: {max(lengths)}")
        print(f"  Over {max_length}: {sum(n > max_length for n in lengths)}")

    total = len(datasets["original"])
    print(f"\nExamples fitting in all conditions: {total - len(over_limit)}/{total}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/ragtruth_data.json")
    parser.add_argument("--output_dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--check_lengths", action="store_true")
    args = parser.parse_args()

    samples = json.loads(Path(args.data).read_text(encoding="utf-8"))
    datasets = build_datasets(samples, args.seed)

    inspect_schema(datasets["original"])
    validate(datasets)

    if args.check_lengths:
        check_token_lengths(datasets)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for condition, dataset in datasets.items():
        path = output_dir / f"ragtruth_data2txt_test_{condition}.json"
        path.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {len(dataset)} examples to {path}")

    print("\nUnique sources:", len({
        x["source_id"] for x in datasets["original"]
    }))
    print("\nExample prose prompt:\n")
    print(datasets["prose"][0]["prompt"])


if __name__ == "__main__":
    main()
