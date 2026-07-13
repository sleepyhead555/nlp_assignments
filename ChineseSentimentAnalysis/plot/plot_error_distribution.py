from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import ROOT_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DEFAULT_PREDICTIONS_FILE = (
    ROOT_DIR / "outputs" / "results" / "bert" / "version_v7" / "423" / "chinese_hotel_sentiment_v7_predictions.csv"
)
DEFAULT_OUTPUT_FILE = (
    ROOT_DIR / "outputs" / "results" / "bert" / "version_v7" / "423" / "chinese_hotel_sentiment_v7_error_distribution.png"
)
LENGTH_LABELS = ["短文本", "中等文本", "长文本"]
FIXED_LENGTH_BINS = [0, 50, 150, float("inf")]
FIXED_LENGTH_DESCRIPTIONS = {
    "短文本": "<= 50 字",
    "中等文本": "51-150 字",
    "长文本": "> 150 字",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw error count/rate distributions by text length.")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_FILE, help="Path to predictions CSV file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE, help="Path to output PNG file.")
    return parser.parse_args()


def load_predictions(predictions_path: Path) -> pd.DataFrame:
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    df = pd.read_csv(predictions_path)
    required_columns = {"text", "label_true", "label_pred"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["label_true"] = df["label_true"].astype(int)
    df["label_pred"] = df["label_pred"].astype(int)
    df["text_length"] = df["text"].str.len()
    df["length_bucket"] = pd.cut(
        df["text_length"],
        bins=FIXED_LENGTH_BINS,
        labels=LENGTH_LABELS,
        right=True,
        include_lowest=True,
    )
    return df


def build_length_statistics(df: pd.DataFrame) -> pd.DataFrame:
    error_df = df[df["label_true"] != df["label_pred"]].copy()
    if error_df.empty:
        raise ValueError("No misclassified samples found in predictions file")

    total_counts = df.groupby("length_bucket", observed=False).size().reindex(LENGTH_LABELS, fill_value=0)
    error_counts = error_df.groupby("length_bucket", observed=False).size().reindex(LENGTH_LABELS, fill_value=0)
    error_rates = (error_counts / total_counts.where(total_counts != 0)).fillna(0.0)

    stats_df = pd.DataFrame(
        {
            "总样本数": total_counts.astype(int),
            "错误样本数": error_counts.astype(int),
            "错误率": error_rates.astype(float),
        },
        index=LENGTH_LABELS,
    )
    return stats_df


def annotate_bars(ax, values: list[float], is_percentage: bool = False) -> None:
    max_value = max(values) if values else 0
    offset = max(max_value * 0.01, 0.3 if not is_percentage else 0.003)
    for idx, value in enumerate(values):
        text = f"{value:.2%}" if is_percentage else str(int(value))
        ax.text(idx, value + offset, text, ha="center", va="bottom", fontsize=11)


def save_distribution_figure(stats_df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)

    labels = [f"{label}\n({FIXED_LENGTH_DESCRIPTIONS[label]})" for label in LENGTH_LABELS]

    count_values = stats_df["错误样本数"].tolist()
    axes[0].bar(labels, count_values, color=["#8ecae6", "#fb8500", "#d62828"], width=0.6)
    axes[0].set_title("按文本长度划分的错误数量")
    axes[0].set_ylabel("错误样本数量")
    axes[0].grid(axis="y", alpha=0.3)
    annotate_bars(axes[0], count_values)

    rate_values = stats_df["错误率"].tolist()
    axes[1].bar(labels, rate_values, color=["#8ecae6", "#fb8500", "#d62828"], width=0.6)
    axes[1].set_title("按文本长度划分的错误率")
    axes[1].set_ylabel("错误率")
    axes[1].grid(axis="y", alpha=0.3)
    annotate_bars(axes[1], rate_values, is_percentage=True)

    fig.suptitle("bert-base-chinese 中文酒店情感分类错误样本长度分布", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    predictions_df = load_predictions(args.predictions)
    stats_df = build_length_statistics(predictions_df)
    save_distribution_figure(stats_df, args.output)
    print(f"Saved error distribution figure to: {args.output}")
    print("Length bucket definitions:")
    for label in LENGTH_LABELS:
        print(f"{label}: {FIXED_LENGTH_DESCRIPTIONS[label]}")
    print("Length statistics:")
    print(stats_df.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
