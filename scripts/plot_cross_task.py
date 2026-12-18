import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.analyze_cross_task import cross_task_auroc

TASKS = ["QA", "Summary", "Data2txt"]
SEEDS = [123, 456, 789]


def load_json(path):
    return json.loads(Path(path).read_text())


def mean_matrix(model, samples):
    matrices = []

    for seed in SEEDS:
        preds = load_json(
            f"results/{model}/seed_{seed}/test_preds.json"
        )
        matrix = cross_task_auroc(samples, preds)

        matrices.append([
            [matrix[row][col] for col in TASKS]
            for row in TASKS
        ])

    return 100 * np.mean(matrices, axis=0)


def difference_matrix(comparison):
    results = load_json(
        f"results/significance/{comparison}/"
        "seeds_123_456_789/cross_task.json"
    )["results"]["cross_task"]

    values = np.array([
        [
            100 * results[f"{row}_vs_{col}"]["difference"]
            for col in TASKS
        ]
        for row in TASKS
    ])

    significant = np.array([
        [
            results[f"{row}_vs_{col}"]["excludes_zero"]
            for col in TASKS
        ]
        for row in TASKS
    ])

    return values, significant


samples = [
    x for x in load_json("data/processed/ragtruth_data.json")
    if x["split"] == "test"
]

standard = mean_matrix("standard", samples)
poe, poe_sig = difference_matrix("standard_vs_poe")
reb, reb_sig = difference_matrix("size_matched_vs_rebalanced")

fig, axes = plt.subplots(
    1, 3,
    figsize=(9, 3.2),
    layout="constrained"
)

panels = [
    (standard, None, "(a) Standard", "Blues", 50, 100),
    (poe, poe_sig, "(b) PoE − Standard", "RdBu", -12, 12),
    (reb, reb_sig, "(c) Rebalanced − Size-matched",
     "RdBu", -12, 12),
]

for ax, (values, sig, title, cmap, lo, hi) in zip(axes, panels):
    im = ax.imshow(values, cmap=cmap, vmin=lo, vmax=hi)

    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(3), TASKS, fontsize=8)
    ax.set_yticks(range(3), TASKS, fontsize=8)
    ax.set_xlabel("Faithful response task", fontsize=8)

    for i in range(3):
        for j in range(3):
            value = values[i, j]

            if sig is None:
                label = f"{value:.1f}"
                color = "white" if value > 80 else "black"
            else:
                label = f"{value:+.1f}"
                if sig[i, j]:
                    label += "*"
                color = "white" if abs(value) > 7 else "black"

            ax.text(
                j, i, label,
                ha="center", va="center",
                color=color, fontsize=9
            )

    if sig is None:
        fig.colorbar(
            im, ax=ax,
            shrink=0.70, label="AUROC (%)"
        )

axes[0].set_ylabel("Hallucinated response task", fontsize=8)

fig.colorbar(
    im,
    ax=axes[1:],
    shrink=0.70,
    label="AUROC difference (pp)"
)

out = Path("figures/cross_task_auroc.pdf")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight")

print("Standard, three-seed mean:")
print(np.round(standard, 2))
print(f"Saved {out}")