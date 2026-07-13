from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from config import ROOT_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


DEFAULT_RESULT_DIR = ROOT_DIR / "outputs" / "results" / "bert" / "version_v7" / "423"
DEFAULT_PREDICTIONS_FILE = DEFAULT_RESULT_DIR / "chinese_hotel_sentiment_v7_predictions.csv"
DEFAULT_OUTPUT_FILE = DEFAULT_RESULT_DIR / "chinese_hotel_sentiment_v7_confusion_matrix.png"
DEFAULT_LABELS = ["消极 (0)", "积极 (1)"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw confusion matrix heatmap from prediction results.")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_FILE, help="Path to predictions CSV file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE, help="Path to output PNG file.")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to use. Default uses only test records.",
    )
    return parser.parse_args()


def load_predictions(predictions_path: Path, split_name: str) -> pd.DataFrame:
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    df = pd.read_csv(predictions_path)
    required_columns = {"split", "label_true", "label_pred"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    split_df = df[df["split"].astype(str).str.lower() == split_name.lower()].copy()
    if split_df.empty:
        raise ValueError(f"No rows found for split='{split_name}' in {predictions_path}")

    split_df["label_true"] = split_df["label_true"].astype(int)
    split_df["label_pred"] = split_df["label_pred"].astype(int)
    return split_df


def build_confusion_matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    y_true = df["label_true"].to_numpy()
    y_pred = df["label_pred"].to_numpy()
    count_matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    row_sums = count_matrix.sum(axis=1, keepdims=True)
    normalized_matrix = np.divide(
        count_matrix,
        row_sums,
        out=np.zeros_like(count_matrix, dtype=float),
        where=row_sums != 0,
    )
    return count_matrix, normalized_matrix


def draw_heatmap(ax, matrix: np.ndarray, title: str, labels: list[str], fmt: str, cmap: str) -> None:
    image = ax.imshow(matrix, cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            text = format(value, fmt)
            ax.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=11,
            )

    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def save_confusion_matrix_figure(count_matrix: np.ndarray, normalized_matrix: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=180)
    draw_heatmap(axes[0], count_matrix, "混淆矩阵（计数）", DEFAULT_LABELS, "d", "Blues")
    draw_heatmap(axes[1], normalized_matrix, "混淆矩阵（归一化）", DEFAULT_LABELS, ".3f", "Oranges")
    fig.suptitle("bert-base-chinese 中文酒店情感分类混淆矩阵", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    predictions_df = load_predictions(args.predictions, args.split)
    count_matrix, normalized_matrix = build_confusion_matrices(predictions_df)
    save_confusion_matrix_figure(count_matrix, normalized_matrix, args.output)
    print(f"Saved confusion matrix heatmap to: {args.output}")
    print("Count matrix:")
    print(count_matrix)
    print("Normalized matrix:")
    print(np.round(normalized_matrix, 4))


if __name__ == "__main__":
    main()
