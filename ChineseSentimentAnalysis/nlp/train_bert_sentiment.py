import argparse
import heapq
import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset as HFDataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATASET_DIR = PROJECT_ROOT / "datasets" / "nlp_5"
POS_PATH = DATASET_DIR / "pos.txt"
NEG_PATH = DATASET_DIR / "neg.txt"
MODEL_SOURCE = PROJECT_ROOT / "models" / "bert-base-chinese"
OUTPUT_DIR = BASE_DIR / "bert_outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
SPLITS_DIR = OUTPUT_DIR / "splits"
VALID_METRICS_DIR = OUTPUT_DIR / "valid_metrics"
ARGS_LOG_DIR = OUTPUT_DIR / "train_logs"

RANDOM_STATE = 42
TEST_SIZE = 0.1
VALID_SIZE = 0.2
MAX_LENGTH = 192
BATCH_SIZE = 16
NUM_EPOCHS = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
LABEL_POSITIVE = 1
LABEL_NEGATIVE = 0
MAX_TOP_CHECKPOINTS = 5
# 每个训练 step 末尾都会评估一次、保存一次 candidate checkpoint，
# 再由 TopLossCheckpointsCallback 按历史 eval_loss 选 top 5 保留。
EVAL_SAVE_STEPS = 1


@dataclass(frozen=True)
class TrainConfig:
    pos_path: str = str(POS_PATH)
    neg_path: str = str(NEG_PATH)
    model_source: str = str(MODEL_SOURCE)
    output_dir: str = str(OUTPUT_DIR)
    random_state: int = RANDOM_STATE
    test_size: float = TEST_SIZE
    valid_size: float = VALID_SIZE
    max_length: int = MAX_LENGTH
    batch_size: int = BATCH_SIZE
    num_epochs: int = NUM_EPOCHS
    eval_save_steps: int = EVAL_SAVE_STEPS
    learning_rate: float = LEARNING_RATE
    weight_decay: float = WEIGHT_DECAY
    warmup_ratio: float = WARMUP_RATIO


def clean_text(text: str) -> str:
    return " ".join(str(text).strip().split())


def read_text_lines(path: Path) -> list[str]:
    encodings = ("utf-8", "utf-8-sig", "gb18030", "gbk", "gb2312")
    last_err: UnicodeDecodeError | None = None
    for enc in encodings:
        try:
            with path.open("r", encoding=enc) as handle:
                return [clean_text(line) for line in handle if clean_text(line)]
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
    if last_err:
        raise last_err
    with path.open("r", encoding="utf-8") as handle:
        return [clean_text(line) for line in handle if clean_text(line)]


def build_labeled_dataframe(pos_path: Path = POS_PATH, neg_path: Path = NEG_PATH) -> pd.DataFrame:
    positive_texts = read_text_lines(pos_path)
    negative_texts = read_text_lines(neg_path)
    dataframe = pd.DataFrame(
        {
            "text": positive_texts + negative_texts,
            "label": [LABEL_POSITIVE] * len(positive_texts) + [LABEL_NEGATIVE] * len(negative_texts),
        }
    )
    return dataframe.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def split_dataset(
    dataframe: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    valid_size: float = VALID_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if abs((1.0 - test_size - valid_size) - 0.7) > 1e-8:
        raise ValueError("当前脚本默认按 7:2:1 划分，请确保 train/valid/test 比例为 0.7/0.2/0.1")

    train_valid_df, test_df = train_test_split(
        dataframe,
        test_size=test_size,
        random_state=random_state,
        stratify=dataframe["label"],
    )
    relative_valid_size = valid_size / (1.0 - test_size)
    train_df, valid_df = train_test_split(
        train_valid_df,
        test_size=relative_valid_size,
        random_state=random_state,
        stratify=train_valid_df["label"],
    )
    return train_df.reset_index(drop=True), valid_df.reset_index(drop=True), test_df.reset_index(drop=True)


def to_hf_dataset(dataframe: pd.DataFrame) -> HFDataset:
    return HFDataset.from_dict({"text": dataframe["text"].tolist(), "label": dataframe["label"].tolist()})


def compute_metrics(eval_pred) -> dict[str, float]:
    import numpy as np

    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = float((predictions == labels).mean())

    tp = int(((predictions == 1) & (labels == 1)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
    }


def tokenize_dataset(dataset: HFDataset, tokenizer, max_length: int) -> HFDataset:
    def tokenize(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, padding=False, max_length=max_length)

    encoded = dataset.map(tokenize, batched=True)
    encoded.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    return encoded


def ensure_dirs() -> None:
    for path in (OUTPUT_DIR, CHECKPOINT_DIR, SPLITS_DIR, VALID_METRICS_DIR, ARGS_LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def save_split_files(train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Path]:
    ensure_dirs()
    split_paths = {
        "train": SPLITS_DIR / "train.csv",
        "valid": SPLITS_DIR / "valid.csv",
        "test": SPLITS_DIR / "test.csv",
    }
    train_df.to_csv(split_paths["train"], index=False, encoding="utf-8-sig")
    valid_df.to_csv(split_paths["valid"], index=False, encoding="utf-8-sig")
    test_df.to_csv(split_paths["test"], index=False, encoding="utf-8-sig")
    return split_paths


def log_training_config(
    config: TrainConfig,
    train_size: int,
    valid_size: int,
    test_size_count: int,
    best_checkpoints: list[tuple[float, int, Path]] | None = None,
) -> Path:
    ensure_dirs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = ARGS_LOG_DIR / f"train_args_{timestamp}.txt"
    lines = [
        f"timestamp={timestamp}",
        f"pos_path={config.pos_path}",
        f"neg_path={config.neg_path}",
        f"model_source={config.model_source}",
        f"output_dir={config.output_dir}",
        f"random_state={config.random_state}",
        f"test_size={config.test_size}",
        f"valid_size={config.valid_size}",
        f"train_size={train_size}",
        f"valid_size_count={valid_size}",
        f"test_size_count={test_size_count}",
        f"max_length={config.max_length}",
        f"batch_size={config.batch_size}",
        f"num_epochs={config.num_epochs}",
        f"learning_rate={config.learning_rate}",
        f"weight_decay={config.weight_decay}",
        f"warmup_ratio={config.warmup_ratio}",
    ]
    if best_checkpoints:
        lines.append("")
        lines.append("# Top checkpoints by eval_loss (rank, loss, step, checkpoint_path)")
        for rank, (loss, step, ckpt_path) in enumerate(best_checkpoints, 1):
            lines.append(f"best_rank={rank}\teval_loss={loss:.6f}\tstep={step}\tcheckpoint_path={ckpt_path}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return log_path


def save_valid_metrics(metrics: dict[str, Any], config: TrainConfig, log_path: Path) -> None:
    ensure_dirs()
    json_path = VALID_METRICS_DIR / "valid_metrics.json"
    txt_path = VALID_METRICS_DIR / "valid_metrics.txt"
    payload = {
        "config": asdict(config),
        "log_path": str(log_path),
        "metrics": metrics,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["BERT validation metrics"]
    for key, value in metrics.items():
        lines.append(f"{key}={value}")
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Top-K checkpoint management: only keep checkpoints with the lowest eval_loss
# ---------------------------------------------------------------------------
class TopLossCheckpointsCallback(TrainerCallback):
    """每次 eval 结束后，检查该 step 的 checkpoint 是否进入历史 loss 最小的 K 个。
    - 未进入：删除对应目录
    - 进入：保留，沿用 Trainer 的 `checkpoint-<step>` 命名（不做额外改名）

    这样磁盘上始终只有 loss 最小的 K 个 checkpoint-<step> 目录。
    """

    def __init__(self, checkpoint_root: Path, num_checkpoints: int = MAX_TOP_CHECKPOINTS) -> None:
        self.checkpoint_root = checkpoint_root
        self.num_checkpoints = num_checkpoints
        self._records: dict[int, float] = {}

    @staticmethod
    def _checkpoint_dir(root: Path, step: int) -> Path:
        return root / f"checkpoint-{step}"

    @staticmethod
    def _remove_checkpoint(path: Path) -> None:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)

    def on_evaluate(self, args: Any, state: Any, control: Any, metrics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if metrics is None or state is None:
            return
        eval_loss = metrics.get("eval_loss")
        if eval_loss is None:
            return
        step = state.global_step
        if step in self._records:
            return

        self._records[step] = float(eval_loss)
        top_with_loss = sorted(self._records.items(), key=lambda x: (x[1], -x[0]))[: self.num_checkpoints]
        top_steps = {s for s, _ in top_with_loss}
        in_top = step in top_steps

        if in_top:
            print(
                f"[Epoch {state.epoch:.1f} | Step {step}] eval_loss={eval_loss:.6f}  → 保留 "
                f"({self._checkpoint_dir(self.checkpoint_root, step)})"
            )
        else:
            worst_loss, worst_step = top_with_loss[-1]
            current_dir = self._checkpoint_dir(self.checkpoint_root, step)
            self._remove_checkpoint(current_dir)
            print(
                f"[Epoch {state.epoch:.1f} | Step {step}] eval_loss={eval_loss:.6f}  → 删除 "
                f"(未进 top-{self.num_checkpoints}，当前最差 top 边界: step={worst_step}, loss={worst_loss:.6f})"
            )

        # 把被挤出 top 5 的旧 checkpoint-<step> 目录清掉，磁盘上始终只有 top K 个
        all_steps = sorted(self._records.keys())
        if len(all_steps) > self.num_checkpoints:
            steps_outside_top = [s for s in all_steps if s not in top_steps]
            for s in steps_outside_top:
                self._remove_checkpoint(self._checkpoint_dir(self.checkpoint_root, s))

        print(f"  当前 top-{self.num_checkpoints} 最低 loss checkpoints:")
        for rank, (s, l) in enumerate(top_with_loss, 1):
            marker = " ← best" if rank == 1 else ""
            print(f"    Rank {rank}: step={s}, loss={l:.6f}{marker}")

    def get_top_checkpoints(self) -> list[tuple[float, int, Path]]:
        if not self._records:
            return []
        top_with_loss = sorted(self._records.items(), key=lambda x: (x[1], -x[0]))[: self.num_checkpoints]
        return [
            (loss, step, self._checkpoint_dir(self.checkpoint_root, step))
            for step, loss in top_with_loss
            if self._checkpoint_dir(self.checkpoint_root, step).exists()
        ]


def resolve_checkpoint_path(checkpoint_root: Path, step: int) -> Path:
    return checkpoint_root / f"checkpoint-{step}"


# ---------------------------------------------------------------------------
# Trainer construction
# ---------------------------------------------------------------------------
def build_trainer(
    model, tokenizer, train_dataset, valid_dataset, config: TrainConfig
) -> tuple[Trainer, TopLossCheckpointsCallback]:
    total_steps = max(1, (len(train_dataset) // config.batch_size) * config.num_epochs)
    warmup_steps = int(total_steps * config.warmup_ratio)

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        overwrite_output_dir=True,
        eval_strategy="steps",
        eval_steps=config.eval_save_steps,
        save_strategy="steps",
        save_steps=config.eval_save_steps,
        save_total_limit=None,
        logging_strategy="steps",
        logging_steps=config.eval_save_steps,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_epochs,
        weight_decay=config.weight_decay,
        warmup_steps=warmup_steps,
        seed=config.random_state,
        report_to=[],
    )

    callback = TopLossCheckpointsCallback(checkpoint_root=CHECKPOINT_DIR, num_checkpoints=MAX_TOP_CHECKPOINTS)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.add_callback(callback)
    return trainer, callback


def collect_best_checkpoints(
    callback: TopLossCheckpointsCallback, checkpoint_root: Path
) -> list[tuple[float, int, Path]]:
    return callback.get_top_checkpoints()


def train_model(config: TrainConfig) -> dict[str, Any]:
    ensure_dirs()
    dataframe = build_labeled_dataframe(Path(config.pos_path), Path(config.neg_path))
    train_df, valid_df, test_df = split_dataset(
        dataframe,
        random_state=config.random_state,
        test_size=config.test_size,
        valid_size=config.valid_size,
    )
    split_paths = save_split_files(train_df, valid_df, test_df)

    tokenizer = AutoTokenizer.from_pretrained(config.model_source)
    model = AutoModelForSequenceClassification.from_pretrained(config.model_source, num_labels=2)

    train_dataset = tokenize_dataset(to_hf_dataset(train_df), tokenizer, config.max_length)
    valid_dataset = tokenize_dataset(to_hf_dataset(valid_df), tokenizer, config.max_length)

    trainer, checkpoint_callback = build_trainer(model, tokenizer, train_dataset, valid_dataset, config)
    trainer.train()

    best_checkpoints = collect_best_checkpoints(checkpoint_callback, CHECKPOINT_DIR)
    log_path = log_training_config(
        config, len(train_df), len(valid_df), len(test_df), best_checkpoints=best_checkpoints
    )

    valid_metrics = trainer.evaluate(valid_dataset)
    valid_summary = {
        "train_size": len(train_df),
        "valid_size": len(valid_df),
        "test_size": len(test_df),
        "valid": {key: float(value) for key, value in valid_metrics.items() if isinstance(value, (int, float))},
    }
    save_valid_metrics(valid_summary, config, log_path)

    print("\n=== Training complete — top-5 checkpoints by eval_loss ===")
    for rank, (loss, step, ckpt_path) in enumerate(best_checkpoints, 1):
        print(f"  #{rank}: step={step}, loss={loss:.6f}, path={ckpt_path}")
    print(f"\n  Logged to: {log_path}")

    return {
        "metrics": valid_summary,
        "log_path": str(log_path),
        "best_checkpoints": [
            {"rank": idx + 1, "eval_loss": loss, "step": step, "checkpoint_path": str(ckpt_path)}
            for idx, (loss, step, ckpt_path) in enumerate(best_checkpoints)
        ],
        "split_paths": {name: str(path) for name, path in split_paths.items()},
    }


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Train BERT sentiment classifier with a 7:2:1 train/valid/test split"
    )
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--eval-save-steps", type=int, default=EVAL_SAVE_STEPS,
                        help="每多少个训练 step 做一次评估+保存 candidate checkpoint（建议 ≥1，且需整除关系由 Trainer 校验）")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--valid-size", type=float, default=VALID_SIZE)
    args = parser.parse_args()
    return TrainConfig(
        max_length=args.max_length,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        eval_save_steps=args.eval_save_steps,
        learning_rate=args.learning_rate,
        test_size=args.test_size,
        valid_size=args.valid_size,
    )


def main() -> None:
    result = train_model(parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
