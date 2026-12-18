
# Source-Grounded Hallucination Detection

COMS 4705 Natural Language Processing — Fall 2026

## Overview

This project investigates whether source-grounded hallucination detectors rely on task-specific shortcuts rather than retrieved evidence, and whether a Product-of-Experts (PoE) approach can reduce shortcut reliance and improve generalization.

We use RAGTruth to train and evaluate token-level hallucination detectors based on ModernBERT, following the general methodology of LettuceDetect.

Our experiments examine:

- Shortcut availability through task-only and answer-only baselines.
- Task-specific hallucination prevalence through rebalanced and size-matched training.
- Cross-task ranking behavior and pooled versus task-macro AUROC.
- Sensitivity to source formatting through controlled input transformations.
- Product-of-Experts training as an approach to reducing task-specific shortcut reliance.

## Project Structure

```text
data/
├── processed/                  # Processed datasets and statistics
├── prepare_ragtruth.py          # Dataset preparation and splitting
├── data_utils.py                # Tokenization and label alignment
├── rebalance.py                 # Rebalanced and size-matched datasets
├── format_shift.py              # Format-shifted test datasets
├── check_lengths.py             # Input length analysis
└── evaluate.py                  # Shared evaluation metrics

src/
└── models/                     # Detector and baseline implementations

scripts/
├── train_standard.py            # Train ModernBERT detector variants
├── evaluate_model.py            # Evaluate trained detectors
├── evaluate_lettucedetect.py     # Evaluate LettuceDetect
├── evaluate_format_shift.py      # Format-shift evaluation
├── run_task_only.py              # Task-only baseline
├── eval_majority.py              # Majority-class baseline
├── analyze_cross_task.py         # Cross-task AUROC analysis
├── analyze_disagreements.py      # Standard vs. PoE error analysis
├── analyze_significance.py       # Paired source-level bootstrap comparisons
└── upload_model.py               # Upload checkpoints to Hugging Face

tests/                           # Tests
results/                         # Predictions, metrics, and analyses
checkpoints/                     # Local model checkpoints
```

## Setup

Run all commands from the repository root.

Create and activate a Python virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run tests:

```bash
python -m pytest tests/ -v
```

GPU acceleration is recommended for model training and inference. Dataset preparation and analysis of saved predictions can be performed on CPU.

## Dataset

We use [RAGTruth](https://github.com/ParticleMedia/RAGTruth), which provides generated responses with annotated hallucination spans across three tasks:

- Question answering (QA)
- Summarization (Summary)
- Data-to-text generation (Data2txt)

### Dataset Splits

| Split | Number of responses |
|---|---:|
| Train | 13,584 |
| Development | 1,506 |
| Test | 2,700 |
| Total | 17,790 |

Development examples are selected at the source level to prevent responses associated with the same source from appearing in both training and development sets.

The test set contains 900 responses per task.

### Dataset Preparation

The processed datasets are stored in `data/processed/`.

To regenerate the original dataset, obtain `response.jsonl` and `source_info.jsonl` from RAGTruth and run:

```bash
python -m data.prepare_ragtruth \
    --input_dir /path/to/RAGTruth/dataset \
    --output_dir data/processed
```

This produces:

- `ragtruth_data.json`
- `ragtruth_stats.json`

### Tokenization and Labels

The standard detector receives the source-containing prompt and generated answer as input.

| Label | Meaning |
|---|---|
| `0` | Non-hallucinated answer token |
| `1` | Hallucinated answer token |
| `-100` | Ignored token |

Only answer tokens receive classification labels. Prompt and special tokens are excluded from the classification loss.

Character-level hallucination annotations are aligned to answer tokens using tokenizer offset mappings.

The maximum input sequence length is 4,096 tokens.

## Experimental Conditions

| Experiment | Description |
|---|---|
| Majority | Predicts the majority training token class. |
| Task-only | Predicts hallucination likelihood using task-specific training prevalence. |
| Answer-only | Receives the generated answer without the source-containing prompt. |
| LettuceDetect | Pretrained external hallucination detection baseline. |
| Standard | ModernBERT token classifier trained on the original training set. |
| Rebalanced | Trained on a subset with approximately equal hallucination prevalence across tasks. |
| Size-matched | Trained on an equally sized subset preserving the original task-specific prevalence. |
| PoE | Incorporates task-specific token-level hallucination priors during training. |

The standard detector does not receive `task_type` as an explicit input, although task identity may be inferred from the prompt or answer.

For PoE, the task-specific bias expert is incorporated into the training objective. At inference time, only the learned detector is used.

The task-only baseline uses the fraction of training responses in each task containing a hallucination. PoE instead uses the fraction of labeled answer tokens that are hallucinated in each task, computed from the full training split with the detector's tokenizer. The token priors remain fixed during training; they do not use development or test labels.
 
| Task | Training response prevalence | Training token prevalence (PoE) |
|---|---:|---:|
| QA | 31.4% | 8.4% |
| Summary | 31.1% | 3.1% |
| Data2txt | 69.2% | 4.8% |

### Rebalanced and Size-Matched Datasets

Generate both training subsets:

```bash
python -m data.rebalance --seed 42
```

The rebalanced dataset approximately equalizes response-level hallucination prevalence across tasks while preserving overall prevalence and relative task proportions.

The size-matched control retains the same number of examples per task as the rebalanced dataset but preserves the original task-specific hallucination prevalence.

Both subsets contain 7,551 training responses. The development and test sets remain unchanged.

Generated files:

```text
data/processed/ragtruth_rebalanced.json
data/processed/ragtruth_rebalanced_stats.json
data/processed/ragtruth_size_matched.json
data/processed/ragtruth_size_matched_stats.json
```

## Training

The trainable detectors use `answerdotai/ModernBERT-base` with a binary token classification head.

The supported training experiments are:

- `standard`
- `answer_only`
- `rebalanced`
- `size_matched`
- `poe`

### Train an Individual Model

```bash
python -m scripts.train_standard \
    --experiment standard \
    --seed 123
```

The training script automatically selects the appropriate dataset for the specified experiment.

By default, checkpoints and training metadata are saved to:

```text
checkpoints/<experiment>/seed_<seed>/
├── final/
├── training_history.json
└── training_summary.json
```

### Product-of-Experts Detector
 
Train and evaluate the PoE detector on the original RAGTruth split:
 
```bash
python -m scripts.train_standard \
    --experiment poe \
    --seed 123
 
python -m scripts.evaluate_model \
    --model_path checkpoints/poe/seed_123/final \
    --tune_on_dev \
    --output_dir results/poe/seed_123
```
 
The PoE objective is implemented in `src/models/poe_loss.py` and integrated into the shared trainer in `src/train.py`. The training summary records the token priors and best validation checkpoint. The environment used for all three PoE runs is recorded in `results/poe/poe_environment.txt`.

### Multiple Training Seeds

We use training seeds 123, 456, and 789 for multi-seed experiments.

The dataset split and subset sampling seed is fixed at 42. Each training seed uses the same dataset for its experimental condition.

For example, train the rebalanced and size-matched detectors:

```bash
for seed in 123 456 789; do
    for experiment in rebalanced size_matched; do
        python -m scripts.train_standard \
            --experiment "$experiment" \
            --seed "$seed"
    done
done
```

The dataset sampling seed should not be changed between training runs.

### Smoke Test

Run a small training job to verify the training pipeline:

```bash
python -m scripts.train_standard \
    --experiment standard \
    --seed 123 \
    --train_limit 32 \
    --val_limit 16 \
    --max_steps 4 \
    --output_dir checkpoints/smoke_test
```

## Evaluation

All detectors are evaluated using the shared metrics in `data/evaluate.py`.

### Metrics

- **Response-level precision, recall, and F1:** A response is classified as hallucinated if its maximum answer-token hallucination probability exceeds the classification threshold.
- **Span-level precision, recall, and F1:** Character-level overlap between predicted and annotated hallucination spans.
- **AUROC:** Threshold-independent discrimination using the maximum answer-token hallucination probability.

Metrics are reported across the full evaluation set, separately for each task, and as an unweighted average across tasks (task-macro).

Response-level baselines without token predictions are evaluated using response-level metrics only.

### Evaluate a Trained Detector

```bash
python -m scripts.evaluate_model \
    --model_path checkpoints/standard/seed_123/final \
    --tune_on_dev \
    --output_dir results/standard/seed_123
```

The classification threshold is selected by maximizing pooled response-level F1 on the development set and is then fixed for test evaluation.

The same procedure is used for the standard, rebalanced, size-matched, and PoE detectors.

For example, evaluate all seeds of the rebalanced and size-matched models:

```bash
for seed in 123 456 789; do
    for experiment in rebalanced size_matched; do
        python -m scripts.evaluate_model \
            --model_path "checkpoints/$experiment/seed_$seed/final" \
            --tune_on_dev \
            --output_dir "results/$experiment/seed_$seed"
    done
done
```

Evaluation saves development predictions, test predictions, and test metrics.

### Answer-Only Detector

The answer-only detector must also be evaluated without the source-containing prompt:

```bash
python -m scripts.train_standard \
    --experiment answer_only \
    --seed 123

python -m scripts.evaluate_model \
    --model_path checkpoints/answer_only/seed_123/final \
    --answer_only \
    --tune_on_dev \
    --output_dir results/answer_only/seed_123
```

### Baselines

Task-only baseline:

```bash
python -m scripts.run_task_only \
    --tokenizer answerdotai/ModernBERT-base
```

Majority-class baseline:

```bash
python -m scripts.eval_majority --split test
```

LettuceDetect:

```bash
python -m scripts.evaluate_lettucedetect
```

LettuceDetect is evaluated using its fixed classification threshold of 0.5.

### Evaluate Saved Predictions

Metrics can be recomputed without loading a model or running inference:

```bash
python -m data.evaluate \
    --data data/processed/ragtruth_data.json \
    --preds results/standard/seed_123/test_preds.json \
    --split test \
    --tune_preds results/standard/seed_123/dev_preds.json
```

Use `--bootstrap` to compute bootstrap confidence intervals for pooled metrics.

## Format-Shift Experiment

To investigate sensitivity to source formatting, we construct four paired versions of the Data2txt test set.

| Condition | Description |
|---|---|
| Original | Unmodified source-containing prompt. |
| Shuffled | Recursively shuffle dictionary keys while preserving values and list order. |
| Instruction control | Remove the explicit JSON-format instruction without changing the source representation. |
| Prose | Convert the structured source into deterministic natural-language sentences using the neutral instruction. |

All conditions contain the same 900 responses from 150 unique sources. Answers, hallucination annotations, example identifiers, and task labels remain unchanged.

### Generate Format-Shifted Datasets

```bash
python -m data.format_shift --seed 42 --check_lengths
```

The script validates dataset alignment, source-level consistency, and preservation of annotations. The optional length check verifies whether transformed inputs exceed the model's maximum sequence length.

### Evaluate Format Sensitivity

Use the classification threshold selected on the original development set for the corresponding model and training seed.

For example, for the standard detector with seed 123:

```bash
python -m scripts.evaluate_format_shift \
    --model_path checkpoints/standard/seed_123/final \
    --threshold 0.30 \
    --original_preds results/standard/seed_123/test_preds.json \
    --output_dir results/format_shift/standard/seed_123
```

The `--original_preds` argument allows existing test predictions to be reused for the original condition.

Use `--reuse_predictions` to recompute metrics from cached predictions without repeating inference, provided the run metadata matches.

### Paired Comparisons

The evaluation computes four comparisons:

- Original → Shuffled: sensitivity to field ordering.
- Original → Instruction control: sensitivity to the explicit JSON instruction.
- Instruction control → Prose: sensitivity to source representation.
- Original → Prose: combined effect of instruction and representation changes.

For each comparison, we report:

- Changes in response F1, span F1, and AUROC.
- Mean signed and absolute response-score changes.
- Prediction flip rates.
- Separate statistics for faithful and hallucinated responses.
- New and corrected false positives and false negatives.

Results are saved under:

```text
results/format_shift/<experiment>/seed_<seed>/
```

The combined metrics and paired comparisons are stored in `format_shift_results.json`.

## Additional Analyses

### Cross-Task AUROC

```bash
python -m scripts.analyze_cross_task
```

This analysis constructs a 3 × 3 AUROC matrix for each detector.

Each cell compares hallucinated responses from the row task against faithful responses from the column task.

Diagonal entries represent within-task discrimination, while off-diagonal entries capture cross-task ranking behavior.

The default analysis uses the saved seed-123 predictions for trained detectors.

### Standard vs. PoE Disagreements

```bash
python -m scripts.analyze_disagreements
```

This analysis compares response-level predictions from the standard and PoE detectors, identifying:

- False positives corrected by PoE.
- False negatives corrected by PoE.
- New false positives introduced by PoE.
- New false negatives introduced by PoE.

The script uses each detector's own development-tuned threshold. It saves counts by task and up to two randomly sampled examples per task and disagreement type (selection seed 0), including the source, response, gold spans, and predicted spans.

By default it compares the seed-123 runs. To analyze another seed, pass that seed's folders and a new output path:

```bash
python -m scripts.analyze_disagreements \
    --standard_dir results/standard/seed_456 \
    --poe_dir results/poe/seed_456 \
    --output results/disagreements/test_standard_vs_poe_seed_456.json
```
 
Saved analysis outputs:
 
- `results/cross_task/test_cross_task_auroc.json`
- `results/disagreements/test_standard_vs_poe.json` (seed 123)
- `results/disagreements/test_standard_vs_poe_seed_456.json`
- `results/disagreements/test_standard_vs_poe_seed_789.json`
 
### Paired Bootstrap Comparisons
 
```bash
python -m scripts.analyze_significance \
    --baseline standard --candidate poe --seeds 123 --analysis all
```

The script resamples source clusters within tasks, using the same resample for both detectors. The saved seed-123 comparison uses 10,000 replicates and reports 95% percentile confidence intervals for metric differences, cross-task AUROC differences, and selected format-shift comparisons. These intervals quantify test-set uncertainty conditional on the trained models, not variation across training seeds.

For all three seeds, run the main and cross-task comparisons separately; format-shift results exist for seed 123 only:

```bash
python -m scripts.analyze_significance \
    --baseline standard --candidate poe --seeds 123 456 789 --analysis main

python -m scripts.analyze_significance \
    --baseline standard --candidate poe --seeds 123 456 789 --analysis cross_task
```

With several seeds, each replicate averages the paired difference over the seed pairs.

Saved outputs: `results/significance/standard_vs_poe/seed_123/all.json` (seed 123) and `main.json` and `cross_task.json` in `results/significance/standard_vs_poe/seeds_123_456_789/` (three seeds).

## Model Checkpoints

Model weights are stored separately from the GitHub repository.

The evaluation scripts accept either a local checkpoint directory or a Hugging Face model identifier through `--model_path`.

The following table lists the Hugging Face checkpoints
for each detector and training seed.

| Detector | Seed 123 | Seed 456 | Seed 789 |
|---|---|---|---|
| Standard | [Model](https://huggingface.co/elchise/ragtruth-modernbert-standard) | [Model](https://huggingface.co/elchise/ragtruth-modernbert-standard-seed-456) | [Model](https://huggingface.co/elchise/ragtruth-modernbert-standard-seed-789) |
| PoE | [Model](https://huggingface.co/aw28/ragtruth-modernbert-poe-seed-123) | [Model](https://huggingface.co/aw28/ragtruth-modernbert-poe-seed-456) | [Model](https://huggingface.co/aw28/ragtruth-modernbert-poe-seed-789) |
| Rebalanced | [Model](https://huggingface.co/elchise/ragtruth-modernbert-rebalanced-seed-123) | — | — |
| Size-matched | [Model](https://huggingface.co/elchise/ragtruth-modernbert-size-matched-seed-123) | — | — |
| Answer-only | [Model](https://huggingface.co/elchise/ragtruth-modernbert-answer-only-seed-123) | — | — |
To upload a trained checkpoint:

```bash
hf auth login

python -m scripts.upload_model \
    --checkpoint checkpoints/standard/seed_123/final \
    --model standard \
    --username YOUR_HF_USERNAME \
    --seed 123
```

Uploaded checkpoints are private by default. Use `--public` to make a checkpoint publicly accessible.

## Results

Experiment outputs are organized by model variant and training seed under `results/`.

These include:

- Training histories and summaries.
- Development and test predictions.
- Evaluation metrics.
- Format-shift predictions and paired comparisons.
- Cross-task AUROC matrices.
- Standard versus PoE disagreement analysis.

For multi-seed experiments, we report the mean and standard deviation across training seeds while holding the dataset fixed. The table below compares the standard and PoE detectors over seeds 123, 456, and 789, each evaluated at its own development-tuned threshold.

| Detector | Thresholds (seeds 123 / 456 / 789) | Response F1 (%) | Span F1 (%) | Pooled AUROC (%) | Task-macro AUROC (%) |
|---|---:|---:|---:|---:|---:|
| Standard | 0.30 / 0.40 / 0.60 | 76.85 ± 1.06 | 55.14 ± 1.54 | 89.11 ± 0.46 | 85.46 ± 0.39 |
| PoE | 0.85 / 0.85 / 0.80 | 76.05 ± 0.49 | 53.62 ± 0.96 | 88.81 ± 0.48 | 85.19 ± 0.57 |

Paired differences with 95% confidence intervals are in `results/significance/standard_vs_poe/seeds_123_456_789/main.json`. The complete per-task metrics and predictions for each seed are in `results/standard/seed_<seed>/` and `results/poe/seed_<seed>/`.

## References

- [RAGTruth](https://github.com/ParticleMedia/RAGTruth)
- [LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect)
- [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base)
