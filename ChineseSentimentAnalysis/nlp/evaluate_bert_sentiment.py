from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset as HFDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

from train_bert_sentiment import LABEL_NEGATIVE, LABEL_POSITIVE, MAX_LENGTH, OUTPUT_DIR, SPLITS_DIR, compute_metrics, tokenize_dataset

DEFAULT_CHECKPOINT_DIRNAME = "v1_output"
DEFAULT_TEST_SPLIT_FILENAME = "test.csv"
LABEL_MAP = {LABEL_NEGATIVE: "negative", LABEL_POSITIVE: "positive"}


def default_checkpoint_path() -> Path:
    return (Path(__file__).resolve().parent / DEFAULT_CHECKPOINT_DIRNAME).resolve()


def default_test_split_path() -> Path:
    return default_checkpoint_path() / "splits" / DEFAULT_TEST_SPLIT_FILENAME


def list_checkpoint_dirs(checkpoint_root: Path) -> list[Path]:
    """按 step 升序返回所有 checkpoint-<step> 目录。"""
    if not checkpoint_root.exists():
        return []
    return sorted(
        (p for p in checkpoint_root.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")),
        key=lambda p: int(p.name.split("-", 1)[1]),
    )


def list_top_checkpoints_file(checkpoint_root: Path) -> Path | None:
    """训练后会在 train_logs/ 下生成 train_args_<ts>.txt，最后一个里记录了 top-5 路径。"""
    train_logs = OUTPUT_DIR / "train_logs"
    if not train_logs.exists():
        return None
    candidates = sorted(train_logs.glob("train_args_*.txt"), reverse=True)
    return candidates[0] if candidates else None


@dataclass(frozen=True)
class EvaluateConfig:
    checkpoint_path: str = ""
    test_split_path: str = ""
    max_length: int = MAX_LENGTH
    batch_size: int = 24

    def resolved_checkpoint_path(self) -> Path:
        return Path(self.checkpoint_path).expanduser() if self.checkpoint_path else default_checkpoint_path()

    def resolved_test_split_path(self) -> Path:
        if self.test_split_path:
            return Path(self.test_split_path).expanduser()
        return default_test_split_path()


def load_test_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"未找到测试集切分文件: {path}。请先运行 train_bert_sentiment.py 生成 train/valid/test 划分。")
    dataframe = pd.read_csv(path)
    required_columns = {"text", "label"}
    if not required_columns.issubset(dataframe.columns):
        raise ValueError(f"测试集文件缺少必要字段: {required_columns}")
    return dataframe


def to_hf_dataset(dataframe: pd.DataFrame) -> HFDataset:
    return HFDataset.from_dict({"text": dataframe["text"].tolist(), "label": dataframe["label"].tolist()})


def build_eval_trainer(model, tokenizer, eval_dataset, config: EvaluateConfig) -> Trainer:
    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "eval_tmp"),
        per_device_eval_batch_size=config.batch_size,
        report_to=[],
    )
    return Trainer(
        model=model,
        args=args,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )


def evaluation_output_dir(weight_dir: Path) -> Path:
    safe_name = weight_dir.name or "checkpoint"
    return OUTPUT_DIR / "evaluations" / safe_name


def save_evaluation_outputs(
    metrics: dict[str, Any],
    predictions_df: pd.DataFrame,
    config: EvaluateConfig,
    weight_dir: Path,
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_json_path = output_dir / "metrics.json"
    metrics_txt_path = output_dir / "metrics.txt"
    predictions_csv_path = output_dir / "predictions.csv"

    payload = {
        "checkpoint_path": config.checkpoint_path,
        "weight_dir": str(weight_dir),
        "test_split_path": config.test_split_path,
        "config": {k: v for k, v in asdict(config).items() if k != "checkpoint_path"},
        "metrics": metrics,
    }
    metrics_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"BERT test evaluation (weight_dir: {weight_dir})"]
    for key, value in metrics.items():
        lines.append(f"{key}={value}")
    metrics_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    predictions_df.to_csv(predictions_csv_path, index=False, encoding="utf-8-sig")
    return {
        "metrics_json": metrics_json_path,
        "metrics_txt": metrics_txt_path,
        "predictions_csv": predictions_csv_path,
    }


def evaluate_model(config: EvaluateConfig) -> dict[str, Any]:
    weight_dir = config.resolved_checkpoint_path()
    if not weight_dir.exists():
        raise FileNotFoundError(f"未找到权重目录: {weight_dir}。请提供有效的 --checkpoint-path。")

    test_split_path = config.resolved_test_split_path()
    test_df = load_test_split(test_split_path)
    tokenizer = AutoTokenizer.from_pretrained(weight_dir)
    model = AutoModelForSequenceClassification.from_pretrained(weight_dir)

    test_dataset = tokenize_dataset(to_hf_dataset(test_df), tokenizer, config.max_length)
    trainer = build_eval_trainer(model, tokenizer, test_dataset, config)

    prediction_output = trainer.predict(test_dataset)
    test_logits = prediction_output.predictions
    test_pred_labels = np.argmax(test_logits, axis=-1)
    test_probabilities = torch.softmax(torch.tensor(test_logits), dim=-1)[:, 1].tolist()
    test_metrics = compute_metrics((test_logits, np.array(test_df["label"].tolist())))

    metrics = {
        "test_size": len(test_df),
        "test": test_metrics,
    }
    predictions_df = pd.DataFrame(
        {
            "text": test_df["text"].tolist(),
            "label_true": test_df["label"].tolist(),
            "label_true_name": [LABEL_MAP[int(item)] for item in test_df["label"].tolist()],
            "label_pred": test_pred_labels.tolist(),
            "label_pred_name": [LABEL_MAP[int(item)] for item in test_pred_labels.tolist()],
            "positive_probability": [float(item) for item in test_probabilities],
        }
    )

    output_dir = evaluation_output_dir(weight_dir)
    output_paths = save_evaluation_outputs(metrics, predictions_df, config, weight_dir, output_dir)
    return {
        "metrics": metrics,
        "checkpoint_path": str(weight_dir),
        "test_split_path": str(test_split_path),
        "output_dir": str(output_dir),
        "output_paths": {name: str(path) for name, path in output_paths.items()},
    }


def parse_args() -> EvaluateConfig:
    parser = argparse.ArgumentParser(description="Evaluate a BERT sentiment checkpoint on the held-out test split")
    parser.add_argument("--checkpoint-path", type=str, default="",
                        help="权重目录路径：直接传入 checkpoint-<step> 目录或包含它们的 v1_output 路径")
    parser.add_argument("--test-split-path", type=str, default="",
                        help="测试集 CSV 路径。留空时默认使用 <checkpoint-path>/splits/test.csv")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    return EvaluateConfig(
        checkpoint_path=args.checkpoint_path,
        test_split_path=args.test_split_path,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )


def main() -> None:
    result = evaluate_model(parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
