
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

CONDITIONS = (
    "original",
    "shuffled",
    "instruction_control",
    "prose",
)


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

        return {
            key: shuffle_fields(val, rng)
            for key, val in items
        }

    if isinstance(value, list):
        return [shuffle_fields(item, rng) for item in value]

    return value


def readable_key(key):
    """Convert field names into readable text."""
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

    key = key.replace("_", " ")
    key = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", key)

    return key.lower()


def render_value(value):
    """Represent values without unnecessary structured-format syntax."""
    if value is None:
        return "unspecified"

    if isinstance(value, bool):
        return str(value).lower()

    if isinstance(value, str):
        return value if value else "an empty string"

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
    rendered = render_value(value)

    # Top-level business information.
    templates = {
        "name": "The business is named {}.",
        "address": "The street address is {}.",
        "city": "The city is {}.",
        "state": "The state is {}.",
        "categories": "The business categories are {}.",
        "business_stars": "The business star rating is {}.",
    }

    if len(path) == 1 and path[0] in templates:
        return templates[path[0]].format(rendered)

    # Business hours.
    if len(path) == 2 and path[0] == "hours":
        return f"The hours for {path[1]} are {rendered}."

    # Parking attributes.
    if len(path) == 3 and path[:2] == (
        "attributes", "BusinessParking"
    ):
        parking = readable_key(path[2])
        return f"The availability of {parking} parking is {rendered}."

    # Ambience attributes.
    if len(path) == 3 and path[:2] == (
        "attributes", "Ambience"
    ):
        ambience = readable_key(path[2])
        return f"The {ambience} ambience attribute is {rendered}."

    # Other business attributes.
    if len(path) == 2 and path[0] == "attributes":
        attribute = readable_key(path[1])
        return f"The {attribute} attribute is {rendered}."

    # Customer reviews.
    if (
        len(path) == 3
        and path[0] == "review_info"
        and isinstance(path[1], int)
    ):
        review = path[1]
        field = path[2]

        if field == "review_stars":
            return (
                f"Customer review {review} "
                f"has a star rating of {rendered}."
            )

        if field == "review_date":
            return (
                f"Customer review {review} "
                f"was posted on {rendered}."
            )

        if field == "review_text":
            return f"Customer review {review} reads:\n{rendered}"

    # Generic fallback for unexpected or nested fields.
    parts = [
        f"item {key}" if isinstance(key, int)
        else readable_key(key)
        for key in path
    ]

    field = " of ".join(reversed(parts))
    return f"The {field} is {rendered}."


def to_prose(source):
    """Convert every source field into deterministic prose."""
    fields = list(iter_fields(source))

    sentences = [
        render_field(path, value)
        for path, value in fields
    ]

    # Check that every leaf field has a corresponding sentence.
    assert len(sentences) == len(fields)

    for (path, value), sentence in zip(fields, sentences):
        assert render_value(value) in sentence, path

        # Preserve nonempty customer review text verbatim.
        if (
            len(path) == 3
            and path[0] == "review_info"
            and path[2] == "review_text"
            and isinstance(value, str)
            and value
        ):
            assert sentence == (
                f"Customer review {path[1]} reads:\n{value}"
            ), path

    return "\n".join(sentences)


def transform_prompt(prompt, seed, source_id):
    """Generate all format conditions for one source."""
    prefix, source_text, source, suffix = extract_source(prompt)

    if prefix.count(JSON_CUE) != 1:
        raise ValueError(
            f"Unexpected instruction for source {source_id}"
        )

    neutral_prefix = prefix.replace(JSON_CUE, "", 1)

    # Independent, reproducible randomization for each source.
    rng = random.Random(f"{seed}:{source_id}")

    shuffled_source = shuffle_fields(source, rng)
    shuffled_text = repr(shuffled_source)

    # Verify that serialization preserves the source.
    assert ast.literal_eval(shuffled_text) == source

    prose_text = to_prose(source)

    return {
        "original": prompt,

        "shuffled": (
            prefix + START + shuffled_text + END + suffix
        ),

        "instruction_control": (
            neutral_prefix + START + source_text + END + suffix
        ),

        "prose": (
            neutral_prefix + START + prose_text + END + suffix
        ),
    }


def build_datasets(samples, seed):
    """Generate paired test datasets with identical answers and labels."""
    original = [
        x for x in samples
        if x["split"] == "test"
        and x["task_type"] == "Data2txt"
    ]

    datasets = {name: [] for name in CONDITIONS}
    cache = {}

    for sample in original:
        source_id = sample["source_id"]

        # Transform each unique source only once.
        if source_id not in cache:
            cache[source_id] = transform_prompt(
                sample["prompt"], seed, source_id
            )

        prompts = cache[source_id]

        assert prompts["original"] == sample["prompt"]

        for condition in CONDITIONS:
            datasets[condition].append({
                **sample,
                "prompt": prompts[condition],
            })

    return datasets


def inspect_schema(samples):
    """Inspect the schema across unique sources."""
    sources = {
        x["source_id"]: x["prompt"]
        for x in samples
    }

    top_level_schemas = Counter()
    field_types = Counter()

    for prompt in sources.values():
        _, _, source, _ = extract_source(prompt)

        top_level_schemas[tuple(sorted(source))] += 1

        for path, value in iter_fields(source):
            # Normalize list indices when comparing schemas.
            normalized_path = ".".join(
                "[]" if isinstance(key, int) else key
                for key in path
            )

            field_types[
                (normalized_path, type(value).__name__)
            ] += 1

    print("\nTop-level schemas:")

    for schema, count in top_level_schemas.items():
        print(f"{count} sources: {schema}")

    print("\nField types:")

    for (path, value_type), count in sorted(field_types.items()):
        print(f"{path}: {value_type} ({count})")


def validate(datasets):
    """Check dataset alignment and source-level consistency."""
    original = datasets["original"]

    assert len(original) == 900
    assert len({x["id"] for x in original}) == 900

    source_counts = Counter(
        x["source_id"] for x in original
    )

    assert len(source_counts) == 150
    assert all(n == 6 for n in source_counts.values())

    for condition, samples in datasets.items():
        assert len(samples) == len(original)

        prompts_by_source = {}

        for a, b in zip(original, samples):
            # Everything except the prompt must remain unchanged.
            assert {
                k: v for k, v in a.items() if k != "prompt"
            } == {
                k: v for k, v in b.items() if k != "prompt"
            }, b["id"]

            assert b["split"] == "test"
            assert b["task_type"] == "Data2txt"

            # All answers for a source must share the same prompt.
            source_id = b["source_id"]

            if source_id not in prompts_by_source:
                prompts_by_source[source_id] = b["prompt"]

            assert prompts_by_source[source_id] == b["prompt"]

            # Hallucination spans must remain valid.
            for label in b["labels"]:
                assert (
                    0 <= label["start"]
                    < label["end"]
                    <= len(b["answer"])
                ), b["id"]

            if condition == "instruction_control":
                assert b["prompt"] == a["prompt"].replace(
                    JSON_CUE, "", 1
                )

            elif condition == "shuffled":
                prefix_a, _, source_a, suffix_a = extract_source(
                    a["prompt"]
                )

                prefix_b, _, source_b, suffix_b = extract_source(
                    b["prompt"]
                )

                assert source_a == source_b
                assert prefix_a == prefix_b
                assert suffix_a == suffix_b

            elif condition == "prose":
                prefix, _, source, suffix = extract_source(
                    a["prompt"]
                )

                expected_prompt = (
                    prefix.replace(JSON_CUE, "", 1)
                    + START
                    + to_prose(source)
                    + END
                    + suffix
                )

                assert b["prompt"] == expected_prompt

        print(f"Validated {condition}: {len(samples)} examples")


def check_token_lengths(datasets, max_length=4096):
    """Check sequence lengths before model-side truncation."""
    import numpy as np
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "answerdotai/ModernBERT-base"
    )

    over_limit = set()

    print("\nToken length statistics:")

    for condition, samples in datasets.items():
        lengths = []

        for sample in samples:
            encoding = tokenizer(
                sample["prompt"],
                sample["answer"],
                truncation=False,
                add_special_tokens=True,
                verbose=False,
            )

            length = len(encoding["input_ids"])
            lengths.append(length)

            if length > max_length:
                over_limit.add(sample["id"])

        print(f"\n{condition}:")
        print(f"  Mean: {np.mean(lengths):.1f}")
        print(f"  Median: {np.median(lengths):.1f}")
        print(f"  Maximum: {max(lengths)}")
        print(
            f"  Over {max_length}: "
            f"{sum(n > max_length for n in lengths)}"
        )

    print(
        "\nExamples fitting in all conditions: "
        f"{len(datasets['original']) - len(over_limit)}"
        f"/{len(datasets['original'])}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/processed/ragtruth_data.json",
    )

    parser.add_argument(
        "--output_dir",
        default="data/processed",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--check_lengths",
        action="store_true",
    )

    args = parser.parse_args()

    with open(args.data, encoding="utf-8") as f:
        samples = json.load(f)

    datasets = build_datasets(samples, args.seed)

    inspect_schema(datasets["original"])
    validate(datasets)

    if args.check_lengths:
        check_token_lengths(datasets)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for condition, dataset in datasets.items():
        path = (
            output_dir
            / f"ragtruth_data2txt_test_{condition}.json"
        )

        path.write_text(
            json.dumps(dataset, ensure_ascii=False),
            encoding="utf-8",
        )

        print(f"Saved {len(dataset)} examples to {path}")

    print("\nUnique sources:", len({
        x["source_id"] for x in datasets["original"]
    }))

    print("\nExample prose prompt:\n")
    print(datasets["prose"][0]["prompt"])


if __name__ == "__main__":
    main()
