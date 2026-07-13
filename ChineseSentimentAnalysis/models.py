from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    get_linear_schedule_with_warmup,
)
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from config import (
    BERT_BATCH_SIZE,
    BERT_CLASSIFIER_LR_MULTIPLIER_fc,
    BERT_EMBEDDING_LR_MULTIPLIER_fc,
    BERT_LAYER_DECAY_FACTOR_fc,
    BERT_LEARNING_RATE,
    BERT_LEARNING_RATE_fc,
    BERT_LR_MODE,
    BERT_MAX_LENGTH,
    BERT_MODEL_NAME,
    BERT_NUM_EPOCHS,
    BERT_WARMUP_RATIO,
    BERT_WEIGHT_DECAY,
    LR_C,
    LR_MAX_ITER,
    MAX_TFIDF_FEATURES,
    MIN_DF,
    RANDOM_STATE,
    TFIDF_NGRAM_RANGE,
)
from utils import compute_classification_metrics


@dataclass
class ClassicalModelBundle:
    vectorizer: TfidfVectorizer
    classifier: LogisticRegression


@dataclass(frozen=True)
class BertCheckpointPaths:
    version_root: Path
    best_history_txt: Path
    metrics_index_json: Path
    final_dir: Path


def load_checkpoint_metrics(metrics_index_json: Path) -> dict:
    if not metrics_index_json.exists():
        return {}
    try:
        payload = json.loads(metrics_index_json.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def find_latest_checkpoint_dir(version_root: Path) -> Path | None:
    checkpoint_dirs: list[tuple[int, Path]] = []
    for path in version_root.iterdir():
        if not path.is_dir():
            continue
        step = get_bert_checkpoint_step(path)
        if step is None:
            continue
        checkpoint_dirs.append((step, path))
    if not checkpoint_dirs:
        return None
    checkpoint_dirs.sort(key=lambda item: item[0])
    return checkpoint_dirs[-1][1]


def get_bert_checkpoint_step(checkpoint_path: Path) -> int | None:
    match = re.search(r"step[_-](\d+)", checkpoint_path.name)
    if match:
        return int(match.group(1))
    match = re.search(r"checkpoint-(\d+)$", checkpoint_path.name)
    if match:
        return int(match.group(1))
    return None


class RollingCheckpointCallback(TrainerCallback):
    def __init__(self, checkpoint_paths: BertCheckpointPaths, keep_top_k: int = 4):
        self.checkpoint_paths = checkpoint_paths
        self.keep_top_k = keep_top_k
        self.step_metrics: dict[int, float] = {}
        self.best_metric: float | None = None
        self.best_step: int | None = None
        self._load_existing_state()

    def _load_existing_state(self) -> None:
        payload = load_checkpoint_metrics(self.checkpoint_paths.metrics_index_json)
        raw_metrics = payload.get("step_metrics", {})
        if isinstance(raw_metrics, dict):
            for step, metric in raw_metrics.items():
                try:
                    self.step_metrics[int(step)] = float(metric)
                except (TypeError, ValueError):
                    continue

        best_metric = payload.get("best_metric")
        if best_metric is not None:
            try:
                self.best_metric = float(best_metric)
            except (TypeError, ValueError):
                self.best_metric = None

        best_step = payload.get("best_step")
        if best_step is not None:
            try:
                self.best_step = int(best_step)
            except (TypeError, ValueError):
                self.best_step = None

    def _metric_improved(self, metric_value: float | None) -> bool:
        if metric_value is None:
            return False
        return self.best_metric is None or metric_value < self.best_metric

    def _checkpoint_dir_for_step(self, step: int) -> Path:
        return self.checkpoint_paths.version_root / f"{PREFIX_CHECKPOINT_DIR}-{step}"

    def _checkpoint_exists(self, step: int) -> bool:
        return self._checkpoint_dir_for_step(step).exists()

    def _append_best_history(self, step: int, metric_value: float) -> None:
        with self.checkpoint_paths.best_history_txt.open("a", encoding="utf-8") as handle:
            handle.write(f"step={step}, eval_loss={metric_value:.8f}\n")

    def _ranked_saved_steps(self) -> list[tuple[int, float]]:
        return sorted(
            ((step, metric) for step, metric in self.step_metrics.items() if self._checkpoint_exists(step)),
            key=lambda item: (item[1], item[0]),
        )

    def _write_metrics_index(self) -> None:
        ranked_steps = self._ranked_saved_steps()
        payload = {
            "best_step": self.best_step,
            "best_metric": self.best_metric,
            "saved_steps": [step for step, _ in ranked_steps[:self.keep_top_k]],
            "step_metrics": {str(step): metric for step, metric in ranked_steps[:self.keep_top_k]},
        }
        self.checkpoint_paths.metrics_index_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _delete_step_checkpoint(self, step: int) -> None:
        checkpoint_dir = self._checkpoint_dir_for_step(step)
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)
        self.step_metrics.pop(step, None)

    def _prune_old_steps(self) -> None:
        ranked_steps = self._ranked_saved_steps()
        drop_steps = [step for step, _ in ranked_steps[self.keep_top_k:]]
        for step in drop_steps:
            self._delete_step_checkpoint(step)

    def on_evaluate(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, metrics=None, **kwargs):
        if not metrics:
            return control
        metric_value = metrics.get("eval_loss")
        if metric_value is None:
            return control

        current_step = int(state.global_step)
        current_metric = float(metric_value)
        self.step_metrics[current_step] = current_metric

        if self._metric_improved(current_metric):
            self.best_metric = current_metric
            self.best_step = current_step
            self._append_best_history(current_step, current_metric)

        self._write_metrics_index()
        return control

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        current_step = int(state.global_step)
        if current_step not in self.step_metrics:
            return control
        if not self._checkpoint_exists(current_step):
            return control

        self._prune_old_steps()
        self._write_metrics_index()
        return control


def build_classical_model() -> Pipeline:
    vectorizer = TfidfVectorizer(
        max_features=MAX_TFIDF_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=MIN_DF,
        max_df=0.95,
        token_pattern=r"(?u)\b\w+\b",
    )
    classifier = LogisticRegression(
        C=LR_C,
        max_iter=LR_MAX_ITER,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=None,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def train_classical_model(train_texts: list[str], train_labels: list[int]) -> Pipeline:
    model = build_classical_model()
    model.fit(train_texts, train_labels)
    return model


def evaluate_classical_model(model: Pipeline, texts: list[str], labels: list[int]) -> dict[str, float]:
    preds = model.predict(texts)
    return compute_classification_metrics(labels, preds)


def save_classical_model(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_classical_model(path: Path) -> Pipeline:
    return joblib.load(path)


def build_bert_components(model_name: str | None = None):
    model_source = model_name or BERT_MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(model_source, num_labels=2)
    return tokenizer, model


def get_standard_optimizer_hparams() -> dict[str, float]:
    return {"learning_rate": BERT_LEARNING_RATE, "weight_decay": BERT_WEIGHT_DECAY}


def get_fc_optimizer_hparams() -> dict[str, float]:
    return {
        "learning_rate_fc": BERT_LEARNING_RATE_fc,
        "layer_decay_factor_fc": BERT_LAYER_DECAY_FACTOR_fc,
        "classifier_lr_multiplier_fc": BERT_CLASSIFIER_LR_MULTIPLIER_fc,
        "embedding_lr_multiplier_fc": BERT_EMBEDDING_LR_MULTIPLIER_fc,
        "weight_decay": BERT_WEIGHT_DECAY,
    }


def build_layerwise_lr_parameter_groups(model) -> list[dict]:
    if not hasattr(model, "bert") or not hasattr(model.bert, "encoder") or not hasattr(model.bert.encoder, "layer"):
        raise ValueError("Layer-wise lr mode currently expects a BERT-style model with bert.encoder.layer")

    no_decay_terms = ("bias", "LayerNorm.bias", "LayerNorm.weight")
    parameter_groups: list[dict] = []
    base_lr = BERT_LEARNING_RATE_fc
    encoder_layers = list(model.bert.encoder.layer)

    def split_decay_params(named_params, lr: float) -> None:
        decay_params = []
        no_decay_params = []
        for name, param in named_params:
            if not param.requires_grad:
                continue
            if any(term in name for term in no_decay_terms):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        if decay_params:
            parameter_groups.append({"params": decay_params, "lr": lr, "weight_decay": BERT_WEIGHT_DECAY})
        if no_decay_params:
            parameter_groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0})

    embedding_lr = base_lr * BERT_EMBEDDING_LR_MULTIPLIER_fc * (BERT_LAYER_DECAY_FACTOR_fc ** len(encoder_layers))
    split_decay_params(model.bert.embeddings.named_parameters(), embedding_lr)

    for reversed_idx, layer_module in enumerate(reversed(encoder_layers)):
        lr = base_lr * (BERT_LAYER_DECAY_FACTOR_fc ** reversed_idx)
        split_decay_params(layer_module.named_parameters(), lr)

    classifier_lr = base_lr * BERT_CLASSIFIER_LR_MULTIPLIER_fc
    classifier_named_params = []
    for attr_name in ("dropout", "classifier", "pre_classifier", "score"):
        module = getattr(model, attr_name, None)
        if module is not None:
            classifier_named_params.extend((f"{attr_name}.{name}", param) for name, param in module.named_parameters())
    if classifier_named_params:
        split_decay_params(classifier_named_params, classifier_lr)

    return parameter_groups


def build_bert_optimizer_and_scheduler(model, training_args: TrainingArguments, total_train_steps: int):
    if BERT_LR_MODE != "fc":
        return None, None

    optimizer = torch.optim.AdamW(build_layerwise_lr_parameter_groups(model))
    warmup_steps = int(training_args.warmup_ratio * total_train_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps,
    )
    return optimizer, scheduler


def get_bert_checkpoint_paths(output_dir: str, version: int) -> BertCheckpointPaths:
    version_root = Path(output_dir) / f"version_v{version}"
    final_dir = version_root / "final"
    best_history_txt = version_root / "best_history.txt"
    metrics_index_json = version_root / "checkpoint_metrics.json"
    for path in (version_root, final_dir):
        path.mkdir(parents=True, exist_ok=True)
    return BertCheckpointPaths(
        version_root=version_root,
        best_history_txt=best_history_txt,
        metrics_index_json=metrics_index_json,
        final_dir=final_dir,
    )


def build_bert_trainer(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    output_dir: str,
    version: int,
    eval_steps: int | None = None,
):
    checkpoint_paths = get_bert_checkpoint_paths(output_dir, version)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    effective_eval_steps = eval_steps or 1
    training_args = TrainingArguments(
        output_dir=str(checkpoint_paths.version_root),
        learning_rate=BERT_LEARNING_RATE if BERT_LR_MODE != "fc" else BERT_LEARNING_RATE_fc,
        per_device_train_batch_size=BERT_BATCH_SIZE,
        per_device_eval_batch_size=BERT_BATCH_SIZE,
        num_train_epochs=BERT_NUM_EPOCHS,
        weight_decay=BERT_WEIGHT_DECAY,
        warmup_ratio=BERT_WARMUP_RATIO,
        logging_dir=str(checkpoint_paths.version_root),
        logging_steps=20,
        evaluation_strategy="steps",
        eval_steps=effective_eval_steps,
        save_strategy="steps",
        save_steps=effective_eval_steps,
        save_total_limit=None,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=RANDOM_STATE,
        report_to=[],
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        metrics = compute_classification_metrics(labels, preds)
        return {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision_macro"],
            "recall": metrics["recall_macro"],
            "f1": metrics["f1_macro"],
        }

    checkpoint_callback = RollingCheckpointCallback(checkpoint_paths)
    optimizer = None
    scheduler = None
    if BERT_LR_MODE == "fc":
        total_train_steps = max(1, int(np.ceil(len(train_dataset) / BERT_BATCH_SIZE)) * BERT_NUM_EPOCHS)
        optimizer, scheduler = build_bert_optimizer_and_scheduler(model, training_args, total_train_steps)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[checkpoint_callback],
        optimizers=(optimizer, scheduler),
    )
    return trainer, checkpoint_paths, checkpoint_callback


def evaluate_bert_model(trainer: Trainer, eval_dataset) -> dict[str, float]:
    predictions = trainer.predict(eval_dataset)
    preds = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids
    metrics = compute_classification_metrics(labels, preds)
    if predictions.metrics and "test_loss" in predictions.metrics:
        metrics["loss"] = float(predictions.metrics["test_loss"])
    return metrics
