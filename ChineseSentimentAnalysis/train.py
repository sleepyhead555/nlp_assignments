from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset as HFDataset

from config import (
    BERT_BATCH_SIZE,
    BERT_CLASSIFIER_LR_MULTIPLIER_fc,
    BERT_EARLY_STOPPING_PATIENCE,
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
    CHINESE_DATA_PATH,
    LABEL_COLUMN,
    LR_C,
    LR_MAX_ITER,
    MAX_DF,
    MAX_TFIDF_FEATURES,
    MIN_DF,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    SAVE_PREDICTIONS,
    TASK_NAME,
    TEST_SIZE,
    TEXT_COLUMN,
    TFIDF_NGRAM_RANGE,
    VALID_SIZE,
    ensure_output_dirs,
    get_versioned_paths,
)
from data import (
    balance_training_set,
    load_chinese_hotel_dataset,
    load_stopwords,
    prepare_classical_texts,
    stratified_split,
)
from models import (
    build_bert_components,
    build_bert_trainer,
    evaluate_bert_model,
    evaluate_classical_model,
    find_latest_checkpoint_dir,
    get_bert_checkpoint_step,
    save_classical_model,
    train_classical_model,
)


def is_valid_hf_checkpoint(checkpoint_dir: Path | None) -> bool:
    if checkpoint_dir is None or not checkpoint_dir.exists() or not checkpoint_dir.is_dir():
        return False
    required_files = [
        "trainer_state.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
    ]
    has_model_weights = (checkpoint_dir / "model.safetensors").exists() or (checkpoint_dir / "pytorch_model.bin").exists()
    return has_model_weights and all((checkpoint_dir / name).exists() for name in required_files)
from utils import append_hparams_log, next_version, save_dataframe, save_json


def build_prediction_frame(texts, labels, preds, split_name: str, model_name: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": split_name,
            "model": model_name,
            "text": texts,
            "label_true": labels,
            "label_pred": preds,
        }
    )


def collect_versioned_files(model_dir: Path, dataset_name: str) -> list[Path]:
    return list(model_dir.rglob(f"{dataset_name}_v*_metrics.csv")) + list(model_dir.rglob(f"{dataset_name}_v*_predictions.csv")) + list(model_dir.rglob(f"{dataset_name}_v*_summary.csv")) + list(model_dir.rglob(f"{dataset_name}_v*_metrics.json")) + list(model_dir.rglob(f"{dataset_name}_v*_predictions.json")) + list(model_dir.rglob(f"{dataset_name}_v*_summary.json"))


def build_hparams(model_key: str) -> dict:
    base_hparams = {
        "task": TASK_NAME,
        "model": model_key,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "valid_size": VALID_SIZE,
    }
    if model_key == "tfidf_lr":
        return {
            **base_hparams,
            "max_tfidf_features": MAX_TFIDF_FEATURES,
            "tfidf_ngram_range": TFIDF_NGRAM_RANGE,
            "min_df": MIN_DF,
            "max_df": MAX_DF,
            "lr_c": LR_C,
            "lr_max_iter": LR_MAX_ITER,
        }
    if model_key == "bert":
        hparams = {
            **base_hparams,
            "bert_model_name": BERT_MODEL_NAME,
            "bert_max_length": BERT_MAX_LENGTH,
            "bert_batch_size": BERT_BATCH_SIZE,
            "bert_num_epochs": BERT_NUM_EPOCHS,
            "bert_warmup_ratio": BERT_WARMUP_RATIO,
            "bert_weight_decay": BERT_WEIGHT_DECAY,
            "bert_early_stopping_patience": BERT_EARLY_STOPPING_PATIENCE,
            "bert_lr_mode": BERT_LR_MODE,
        }
        if BERT_LR_MODE == "fc":
            hparams.update(
                {
                    "bert_learning_rate_fc": BERT_LEARNING_RATE_fc,
                    "bert_layer_decay_factor_fc": BERT_LAYER_DECAY_FACTOR_fc,
                    "bert_classifier_lr_multiplier_fc": BERT_CLASSIFIER_LR_MULTIPLIER_fc,
                    "bert_embedding_lr_multiplier_fc": BERT_EMBEDDING_LR_MULTIPLIER_fc,
                }
            )
        else:
            hparams["bert_learning_rate"] = BERT_LEARNING_RATE
        return hparams
    return base_hparams


def save_metrics_and_predictions(
    model_key: str,
    metrics: dict,
    preds_df: pd.DataFrame,
    version: int,
    step: int | None = None,
    save_hparams: bool = False,
) -> None:
    paths = get_versioned_paths(model_key=model_key, dataset_name=TASK_NAME, version=version, step=step)
    metrics_record = {"model": model_key, "version": version, "step": step, **metrics}
    save_json(metrics_record, paths.metrics_json)
    save_dataframe(pd.DataFrame([metrics_record]), paths.metrics_csv)
    if SAVE_PREDICTIONS:
        save_dataframe(preds_df, paths.predictions_csv)
        save_json(preds_df.to_dict(orient="records"), paths.predictions_json)
    save_json({"task": TASK_NAME, "model": model_key, "version": version, "step": step, "results": metrics}, paths.summary_json)
    save_dataframe(pd.DataFrame([metrics_record]), paths.summary_csv)
    if save_hparams:
        append_hparams_log(paths.hparams_txt, version=version, model_key=model_key, task_name=TASK_NAME, hparams={**build_hparams(model_key), "step": step, "result_dir": str(paths.result_dir)})


def run_classical_pipeline(train_df, valid_df, test_df, stopwords):
    train_df = balance_training_set(train_df)
    train_texts = prepare_classical_texts(train_df, stopwords=stopwords)
    valid_texts = prepare_classical_texts(valid_df, stopwords=stopwords)
    test_texts = prepare_classical_texts(test_df, stopwords=stopwords)

    model = train_classical_model(train_texts, train_df[LABEL_COLUMN].tolist())
    valid_metrics = evaluate_classical_model(model, valid_texts, valid_df[LABEL_COLUMN].tolist())
    test_metrics = evaluate_classical_model(model, test_texts, test_df[LABEL_COLUMN].tolist())

    save_classical_model(model, MODELS_DIR / f"{TASK_NAME}_tfidf_lr.joblib")

    test_preds = model.predict(test_texts)
    preds_df = build_prediction_frame(
        texts=test_df[TEXT_COLUMN].tolist(),
        labels=test_df[LABEL_COLUMN].tolist(),
        preds=test_preds.tolist(),
        split_name="test",
        model_name="tfidf_lr",
    )
    return valid_metrics, test_metrics, preds_df


def to_hf_dataset(df):
    return HFDataset.from_dict({"text": df[TEXT_COLUMN].tolist(), "label": df[LABEL_COLUMN].tolist()})


def tokenize_dataset(dataset, tokenizer):
    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=BERT_MAX_LENGTH)

    dataset = dataset.map(tokenize, batched=True)
    columns = [c for c in dataset.column_names if c not in {"text"}]
    dataset.set_format(type="torch", columns=columns)
    return dataset


def resolve_best_checkpoint_dir(version: int) -> Path:
    version_root = MODELS_DIR / f"{TASK_NAME}_bert" / f"version_v{version}"
    metric_index_file = version_root / "checkpoint_metrics.json"
    if metric_index_file.exists():
        payload = json.loads(metric_index_file.read_text(encoding="utf-8"))
        best_step = payload.get("best_step")
        if best_step is not None:
            best_checkpoint_dir = version_root / f"checkpoint-{int(best_step)}"
            if best_checkpoint_dir.exists():
                return best_checkpoint_dir

        saved_steps = payload.get("saved_steps", [])
        for step in saved_steps:
            checkpoint_dir = version_root / f"checkpoint-{int(step)}"
            if checkpoint_dir.exists():
                return checkpoint_dir

    history_file = version_root / "best_history.txt"
    if history_file.exists():
        history_lines = [line.strip() for line in history_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        for line in reversed(history_lines):
            match = re.search(r"step=(\d+)", line)
            if not match:
                continue
            checkpoint_dir = version_root / f"checkpoint-{int(match.group(1))}"
            if checkpoint_dir.exists():
                return checkpoint_dir

    raise FileNotFoundError(f"No saved checkpoint found for bert version v{version}: {version_root}")


def train_bert_pipeline(train_df, valid_df, version: int):
    version_root = MODELS_DIR / f"{TASK_NAME}_bert" / f"version_v{version}"
    resume_checkpoint = find_latest_checkpoint_dir(version_root) if version_root.exists() else None
    valid_resume_checkpoint = is_valid_hf_checkpoint(resume_checkpoint)

    if valid_resume_checkpoint:
        print(f"Resuming full trainer state from checkpoint: {resume_checkpoint}")
    elif resume_checkpoint:
        print(f"Checkpoint is incomplete for full resume: {resume_checkpoint}")
        print("Falling back to loading model weights only and continuing training without optimizer/scheduler/global_step state.")
    else:
        print(f"Starting new training run for version v{version}")

    model_source = str(resume_checkpoint) if resume_checkpoint else None
    tokenizer, model = build_bert_components(model_source)
    train_hf = tokenize_dataset(to_hf_dataset(train_df), tokenizer)
    valid_hf = tokenize_dataset(to_hf_dataset(valid_df), tokenizer)

    trainer, checkpoint_paths, checkpoint_callback = build_bert_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_hf,
        eval_dataset=valid_hf,
        output_dir=str(MODELS_DIR / f"{TASK_NAME}_bert"),
        version=version,
    )
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if valid_resume_checkpoint else None)

    best_step = checkpoint_callback.best_step or trainer.state.global_step
    final_dir = checkpoint_paths.final_dir / f"best_v{version}_step_{best_step}"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(final_dir)
    return trainer, checkpoint_paths, checkpoint_callback, final_dir, best_step


def evaluate_bert_checkpoint(valid_df, test_df, checkpoint_path: Path):
    runtime_dir = MODELS_DIR / f"{TASK_NAME}_bert" / "eval_runtime"
    if runtime_dir.exists():
        shutil.rmtree(runtime_dir)

    tokenizer, model = build_bert_components(str(checkpoint_path))
    valid_hf = tokenize_dataset(to_hf_dataset(valid_df), tokenizer)
    test_hf = tokenize_dataset(to_hf_dataset(test_df), tokenizer)

    valid_trainer, _, _ = build_bert_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=valid_hf,
        eval_dataset=valid_hf,
        output_dir=str(runtime_dir),
        version=0,
        eval_steps=max(1, len(valid_hf) // BERT_BATCH_SIZE),
    )

    valid_metrics = valid_trainer.evaluate(valid_hf)
    test_metrics = evaluate_bert_model(valid_trainer, test_hf)
    preds_output = valid_trainer.predict(test_hf)
    preds = np.argmax(preds_output.predictions, axis=-1)
    preds_df = build_prediction_frame(
        texts=test_df[TEXT_COLUMN].tolist(),
        labels=test_df[LABEL_COLUMN].tolist(),
        preds=preds.tolist(),
        split_name="test",
        model_name="bert",
    )
    checkpoint_step = get_bert_checkpoint_step(checkpoint_path)
    return valid_metrics, test_metrics, preds_df, checkpoint_step


def run_bert_train_eval_pipeline(train_df, valid_df, test_df, version: int):
    trainer, checkpoint_paths, checkpoint_callback, final_dir, best_step = train_bert_pipeline(train_df, valid_df, version)
    valid_hf = tokenize_dataset(to_hf_dataset(valid_df), trainer.tokenizer)
    test_hf = tokenize_dataset(to_hf_dataset(test_df), trainer.tokenizer)
    valid_metrics = trainer.evaluate(valid_hf)
    test_metrics = evaluate_bert_model(trainer, test_hf)
    preds_output = trainer.predict(test_hf)
    preds = np.argmax(preds_output.predictions, axis=-1)
    preds_df = build_prediction_frame(
        texts=test_df[TEXT_COLUMN].tolist(),
        labels=test_df[LABEL_COLUMN].tolist(),
        preds=preds.tolist(),
        split_name="test",
        model_name="bert",
    )
    final_step = checkpoint_callback.best_step or trainer.state.global_step
    return valid_metrics, test_metrics, preds_df, final_dir, final_step


def main():
    parser = argparse.ArgumentParser(description="Chinese hotel sentiment analysis")
    parser.add_argument("--model", choices=["tfidf_lr", "bert", "all"], default="all")
    parser.add_argument("--mode", choices=["train", "eval", "train_eval"], default="train_eval")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--version", type=int, default=None)
    args = parser.parse_args()

    ensure_output_dirs()
    df = load_chinese_hotel_dataset(CHINESE_DATA_PATH)
    split = stratified_split(df)
    stopwords = load_stopwords()

    if args.model in {"tfidf_lr", "all"} and args.mode != "eval":
        model_dir = RESULTS_DIR / "tfidf_lr"
        version = next_version(collect_versioned_files(model_dir, TASK_NAME))
        valid_metrics, test_metrics, preds_df = run_classical_pipeline(split.train, split.valid, split.test, stopwords)
        save_metrics_and_predictions("tfidf_lr", {"valid": valid_metrics, "test": test_metrics}, preds_df, version, save_hparams=True)

    if args.model in {"bert", "all"}:
        model_dir = RESULTS_DIR / "bert"
        version = args.version if args.version is not None else next_version(collect_versioned_files(model_dir, TASK_NAME))

        if args.mode == "train":
            _, _, _, final_dir, final_step = train_bert_pipeline(split.train, split.valid, version)
            hparams_paths = get_versioned_paths(model_key="bert", dataset_name=TASK_NAME, version=version, step=final_step)
            append_hparams_log(
                hparams_paths.hparams_txt,
                version=version,
                model_key="bert",
                task_name=TASK_NAME,
                hparams={**build_hparams("bert"), "step": final_step, "result_dir": str(hparams_paths.result_dir), "final_model_dir": str(final_dir)},
            )
        elif args.mode == "eval":
            checkpoint_path = Path(args.checkpoint) if args.checkpoint else resolve_best_checkpoint_dir(version)
            valid_metrics, test_metrics, preds_df, checkpoint_step = evaluate_bert_checkpoint(split.valid, split.test, checkpoint_path)
            save_metrics_and_predictions("bert", {"valid": valid_metrics, "test": test_metrics}, preds_df, version, step=checkpoint_step, save_hparams=False)
        else:
            valid_metrics, test_metrics, preds_df, final_dir, final_step = run_bert_train_eval_pipeline(split.train, split.valid, split.test, version)
            save_metrics_and_predictions("bert", {"valid": valid_metrics, "test": test_metrics}, preds_df, version, step=final_step, save_hparams=True)


if __name__ == "__main__":
    main()
