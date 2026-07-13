from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ROOT_DIR = Path(r"D:/machine_learning_pww")
DATA_DIR = ROOT_DIR / "datasets"
CHINESE_DATA_PATH = DATA_DIR / "ChineseNlpCorpus" / "datasets" / "ChnSentiCorp_htl_all" / "ChnSentiCorp_htl_all.csv"
IMDB_DATA_PATH = DATA_DIR / "IMDB"
STOPWORDS_PATH = ROOT_DIR / "hit_stopwords.txt"
OUTPUT_DIR = ROOT_DIR / "outputs"
RESULTS_DIR = OUTPUT_DIR / "results"
MODELS_DIR = OUTPUT_DIR / "models"
LOGS_DIR = OUTPUT_DIR / "logs"

RANDOM_STATE = 42
TEST_SIZE = 0.2
VALID_SIZE = 0.1
MAX_TFIDF_FEATURES = 50000
TFIDF_NGRAM_RANGE = (1, 2)
MIN_DF = 2
MAX_DF = 0.95
LR_C = 4.0
LR_MAX_ITER = 2000
BERT_MODEL_NAME = r"D:\machine_learning_pww\models\bert-base-chinese"
BERT_MAX_LENGTH = 192
BERT_BATCH_SIZE = 24
BERT_NUM_EPOCHS = 3
BERT_LEARNING_RATE = 2e-5
BERT_WARMUP_RATIO = 0.1
BERT_WEIGHT_DECAY = 0.01
BERT_EARLY_STOPPING_PATIENCE = 2
BERT_LR_MODE = "fc"    # standard, fc
BERT_LEARNING_RATE_fc = 2e-5
BERT_LAYER_DECAY_FACTOR_fc = 0.95
BERT_CLASSIFIER_LR_MULTIPLIER_fc = 1.25
BERT_EMBEDDING_LR_MULTIPLIER_fc = 1.0
DEVICE = "cuda"
SAVE_LOGITS = False
SAVE_PREDICTIONS = True

TASK_NAME = "chinese_hotel_sentiment"
LABEL_COLUMN = "label"
TEXT_COLUMN = "review"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0

ResultFormat = Literal["csv", "json"]

MODEL_OUTPUT_NAMES = {
    "tfidf_lr": "tfidf_lr",
    "bert": "bert",
}


@dataclass(frozen=True)
class TrainOutputPaths:
    metrics_csv: Path
    metrics_json: Path
    predictions_csv: Path
    predictions_json: Path
    summary_csv: Path
    summary_json: Path
    hparams_txt: Path
    result_dir: Path


def ensure_output_dirs() -> None:
    for path in (OUTPUT_DIR, RESULTS_DIR, MODELS_DIR, LOGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def get_model_results_dir(model_key: str) -> Path:
    return RESULTS_DIR / MODEL_OUTPUT_NAMES[model_key]


def get_versioned_paths(model_key: str, dataset_name: str, version: int, step: int | None = None) -> TrainOutputPaths:
    model_results_dir = get_model_results_dir(model_key)
    if model_key == "bert":
        version_dir = model_results_dir / f"version_v{version}"
        result_dir = version_dir / (str(step) if step is not None else "unknown_step")
    else:
        result_dir = model_results_dir
    stem = f"{dataset_name}_v{version}"
    return TrainOutputPaths(
        metrics_csv=result_dir / f"{stem}_metrics.csv",
        metrics_json=result_dir / f"{stem}_metrics.json",
        predictions_csv=result_dir / f"{stem}_predictions.csv",
        predictions_json=result_dir / f"{stem}_predictions.json",
        summary_csv=result_dir / f"{stem}_summary.csv",
        summary_json=result_dir / f"{stem}_summary.json",
        hparams_txt=LOGS_DIR / f"{model_key}_hparams.txt",
        result_dir=result_dir,
    )
