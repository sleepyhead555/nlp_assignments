from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import thulac
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from config import (
    CHINESE_DATA_PATH,
    IMDB_DATA_PATH,
    LABEL_COLUMN,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    RANDOM_STATE,
    STOPWORDS_PATH,
    TEXT_COLUMN,
    TEST_SIZE,
    VALID_SIZE,
)
from utils import clean_text


@dataclass
class DatasetSplit:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def load_chinese_hotel_dataset(path: Path | str = CHINESE_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[[LABEL_COLUMN, TEXT_COLUMN]].dropna().reset_index(drop=True)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str).map(clean_text)
    return df


def load_imdb_dataset(path: Path | str = IMDB_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    train_path = path / "labeledTrainData.tsv"
    df = pd.read_csv(train_path, sep="\t")
    if "sentiment" not in df.columns or "review" not in df.columns:
        raise ValueError("Unexpected IMDB file format")
    df = df[["sentiment", "review"]].dropna().reset_index(drop=True)
    df = df.rename(columns={"sentiment": LABEL_COLUMN, "review": TEXT_COLUMN})
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str).map(clean_text)
    return df


def stratified_split(df: pd.DataFrame, label_col: str = LABEL_COLUMN) -> DatasetSplit:
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[label_col],
    )
    relative_valid_size = VALID_SIZE / (1.0 - TEST_SIZE)
    train_df, valid_df = train_test_split(
        train_df,
        test_size=relative_valid_size,
        random_state=RANDOM_STATE,
        stratify=train_df[label_col],
    )
    return DatasetSplit(
        train=train_df.reset_index(drop=True),
        valid=valid_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )


def load_stopwords(path: Path | str = STOPWORDS_PATH) -> set[str]:
    with Path(path).open("r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def build_thulac_tokenizer(user_dict: str | None = None):
    return thulac.thulac(seg_only=True, user_dict=user_dict)


def tokenize_texts(texts: list[str], tokenizer=None) -> list[str]:
    if tokenizer is None:
        tokenizer = build_thulac_tokenizer()
    tokenized_texts = []
    for text in texts:
        tokens = tokenizer.cut(text, text=True)
        tokenized_texts.append(tokens)
    return tokenized_texts


def apply_stopwords(texts: list[str], stopwords: set[str], tokenizer=None) -> list[str]:
    if tokenizer is None:
        tokenizer = build_thulac_tokenizer()
    cleaned = []
    for text in texts:
        tokens = tokenizer.cut(text, text=True).split()
        filtered = [token for token in tokens if token not in stopwords and len(token.strip()) > 0]
        cleaned.append(" ".join(filtered))
    return cleaned


def prepare_classical_texts(df: pd.DataFrame, stopwords: set[str], tokenizer=None) -> list[str]:
    return apply_stopwords(df[TEXT_COLUMN].tolist(), stopwords=stopwords, tokenizer=tokenizer)


def balance_training_set(df: pd.DataFrame, label_col: str = LABEL_COLUMN) -> pd.DataFrame:
    counts = df[label_col].value_counts()
    if counts.nunique() == 1:
        return df
    majority_label = counts.idxmax()
    minority_label = counts.idxmin()
    majority_df = df[df[label_col] == majority_label]
    minority_df = df[df[label_col] == minority_label]
    minority_upsampled = resample(
        minority_df,
        replace=True,
        n_samples=len(majority_df),
        random_state=RANDOM_STATE,
    )
    balanced = pd.concat([majority_df, minority_upsampled]).sample(frac=1.0, random_state=RANDOM_STATE)
    return balanced.reset_index(drop=True)
