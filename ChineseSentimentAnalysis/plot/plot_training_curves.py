from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import ROOT_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DEFAULT_TRAINER_STATE = (
    ROOT_DIR
    / "outputs"
    / "models"
    / "chinese_hotel_sentiment_bert"
    / "version_v8"
    / "checkpoint-425"
    / "trainer_state.json"
)
DEFAULT_OUTPUT_FILE = ROOT_DIR / "outputs" / "results" / "bert" / "version_v8" / "425" / "chinese_hotel_sentiment_v8_training_validation_curves.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw training and validation curves from trainer_state.json.")
    parser.add_argument("--trainer-state", type=Path, default=DEFAULT_TRAINER_STATE, help="Path to trainer_state.json.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE, help="Path to output PNG file.")
    return parser.parse_args()


def load_log_history(trainer_state_path: Path) -> list[dict]:
    if not trainer_state_path.exists():
        raise FileNotFoundError(f"trainer_state.json not found: {trainer_state_path}")

    with trainer_state_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    log_history = payload.get("log_history")
    if not isinstance(log_history, list) or not log_history:
        raise ValueError(f"No log_history found in {trainer_state_path}")
    return log_history


def build_metric_frames(log_history: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_records: list[dict] = []
    eval_records: list[dict] = []

    for entry in log_history:
        if not isinstance(entry, dict):
            continue
        step = entry.get("step")
        epoch = entry.get("epoch")
        if step is None or epoch is None:
            continue

        if "loss" in entry:
            train_records.append(
                {
                    "step": int(step),
                    "epoch": float(epoch),
                    "loss": float(entry["loss"]),
                }
            )

        if "eval_loss" in entry:
            eval_records.append(
                {
                    "step": int(step),
                    "epoch": float(epoch),
                    "eval_loss": float(entry["eval_loss"]),
                    "eval_accuracy": float(entry.get("eval_accuracy")) if entry.get("eval_accuracy") is not None else None,
                    "eval_f1": float(entry.get("eval_f1")) if entry.get("eval_f1") is not None else None,
                }
            )

    train_df = pd.DataFrame(train_records).drop_duplicates(subset="step").sort_values("step")
    eval_df = pd.DataFrame(eval_records).drop_duplicates(subset="step").sort_values("step")

    if train_df.empty and eval_df.empty:
        raise ValueError("No train/eval metrics found in log_history")
    return train_df, eval_df


def save_curves_figure(train_df: pd.DataFrame, eval_df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)

    if not train_df.empty:
        axes[0].plot(train_df["step"], train_df["loss"], color="#1f77b4", linewidth=2, label="训练损失")
    if not eval_df.empty:
        axes[0].plot(eval_df["step"], eval_df["eval_loss"], color="#d62728", linewidth=2, label="验证损失")
    axes[0].set_title("损失曲线")
    axes[0].set_xlabel("训练步数")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    metric_plotted = False
    if not eval_df.empty and "eval_accuracy" in eval_df:
        axes[1].plot(eval_df["step"], eval_df["eval_accuracy"], color="#2ca02c", linewidth=2, label="验证准确率")
        metric_plotted = True
    if not eval_df.empty and "eval_f1" in eval_df:
        axes[1].plot(eval_df["step"], eval_df["eval_f1"], color="#9467bd", linewidth=2, label="验证 F1")
        metric_plotted = True
    axes[1].set_title("验证指标曲线")
    axes[1].set_xlabel("训练步数")
    axes[1].set_ylabel("Score")
    axes[1].grid(True, alpha=0.3)
    if metric_plotted:
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "未找到可绘制的验证指标", ha="center", va="center", transform=axes[1].transAxes)

    fig.suptitle("bert-base-chinese 中文酒店情感分类训练/验证曲线", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    log_history = load_log_history(args.trainer_state)
    train_df, eval_df = build_metric_frames(log_history)
    save_curves_figure(train_df, eval_df, args.output)
    print(f"Saved training/validation curves to: {args.output}")
    print(f"Train points: {len(train_df)}")
    print(f"Eval points: {len(eval_df)}")


if __name__ == "__main__":
    main()
