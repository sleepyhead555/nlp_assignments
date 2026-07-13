from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import thulac
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATASET_DIR = PROJECT_ROOT / "datasets" / "nlp_5"
DEFAULT_DATASET_PATH = DATASET_DIR / "流浪地球.csv"
DEFAULT_STOPWORDS_PATH = DATASET_DIR / "stoplist.txt"
DEFAULT_ALT_STOPWORDS_PATH = PROJECT_ROOT / "hit_stopwords.txt"
DEFAULT_SENTIMENT_LEXICON_PATH = DATASET_DIR / "BosonNLP_sentiment_score.txt"
DEFAULT_DEGREE_WORDS_PATH = DATASET_DIR / "程度副词（中文）.txt"
DEFAULT_NEGATION_WORDS_PATH = DATASET_DIR / "否定词.txt"
DEFAULT_OUTPUT_PATH = BASE_DIR / "lexicon_analysis_results.json"

PUNCT_PATTERN = re.compile(r"^[\W_]+$", re.UNICODE)
TEXT_COLUMN = "content"
DEFAULT_NEGATION_WINDOW = 3
DEFAULT_TOP_K = 20


@dataclass(frozen=True)
class WordSentimentScore:
    word: str
    index: int
    base_score: float
    degree_words: list[str]
    degree_multiplier: float
    negation_words: list[str]
    negation_count: int
    negated: bool
    final_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "index": self.index,
            "base_score": self.base_score,
            "degree_words": self.degree_words,
            "degree_multiplier": self.degree_multiplier,
            "negation_words": self.negation_words,
            "negation_count": self.negation_count,
            "negated": self.negated,
            "final_score": self.final_score,
        }


class ThuLacTokenizer:
    def __init__(self) -> None:
        self._tokenizer = thulac.thulac(seg_only=True)

    def cut(self, text: str) -> list[str]:
        segmented = self._tokenizer.cut(text, text=True)
        return [token.strip() for token in segmented.split() if token.strip()]


_TOKENIZER: ThuLacTokenizer | None = None


def get_tokenizer() -> ThuLacTokenizer:
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = ThuLacTokenizer()
    return _TOKENIZER


def read_lines(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def load_stopwords(path: Path = DEFAULT_STOPWORDS_PATH) -> set[str]:
    return set(read_lines(path))


def load_sentiment_lexicon(path: Path = DEFAULT_SENTIMENT_LEXICON_PATH) -> dict[str, float]:
    lexicon: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.rsplit(maxsplit=1)
            if len(parts) != 2:
                continue
            word, score = parts
            try:
                lexicon[word] = float(score)
            except ValueError:
                continue
    return lexicon


def load_degree_words(path: Path = DEFAULT_DEGREE_WORDS_PATH) -> dict[str, float]:
    degree_words: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.rsplit(maxsplit=1)
            if len(parts) != 2:
                continue
            word, weight = parts
            try:
                degree_words[word] = float(weight)
            except ValueError:
                continue
    return degree_words


def load_negation_words(path: Path = DEFAULT_NEGATION_WORDS_PATH) -> set[str]:
    return set(read_lines(path))


def normalize_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_valid_token(token: str) -> bool:
    return bool(token) and not PUNCT_PATTERN.match(token)


def tokenize_text(text: str) -> list[str]:
    return [token for token in get_tokenizer().cut(normalize_text(text)) if is_valid_token(token)]


def filter_stopwords(tokens: list[str], stopwords: set[str]) -> list[str]:
    return [token for token in tokens if token not in stopwords and is_valid_token(token)]


def extract_keywords(tokens: list[str], top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
    counter = Counter(tokens)
    return [{"word": word, "count": count} for word, count in counter.most_common(top_k)]


def extract_tfidf_keywords(texts: list[str], top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
    if not texts:
        return []
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    matrix = vectorizer.fit_transform(texts)
    scores = matrix.sum(axis=0).A1
    words = vectorizer.get_feature_names_out()
    ranked_indices = scores.argsort()[::-1][:top_k]
    return [
        {"word": words[index], "tfidf": float(scores[index])}
        for index in ranked_indices
        if scores[index] > 0
    ]


def compute_word_sentiment_scores(
    tokens: list[str],
    sentiment_lexicon: dict[str, float],
    degree_words: dict[str, float],
    negation_words: set[str],
    negation_window: int = DEFAULT_NEGATION_WINDOW,
) -> list[WordSentimentScore]:
    word_scores: list[WordSentimentScore] = []
    for index, token in enumerate(tokens):
        if token not in sentiment_lexicon:
            continue

        base_score = sentiment_lexicon[token]
        left_context = tokens[max(0, index - negation_window):index]
        matched_degree_words = [word for word in left_context if word in degree_words]
        matched_negation_words = [word for word in left_context if word in negation_words]

        degree_multiplier = 1.0
        for word in matched_degree_words:
            degree_multiplier *= degree_words[word]
        degree_multiplier = min(degree_multiplier, 8.0)

        negation_count = len(matched_negation_words)
        negated = negation_count % 2 == 1
        final_score = base_score * degree_multiplier
        if negated:
            final_score *= -1

        word_scores.append(
            WordSentimentScore(
                word=token,
                index=index,
                base_score=base_score,
                degree_words=matched_degree_words,
                degree_multiplier=degree_multiplier,
                negation_words=matched_negation_words,
                negation_count=negation_count,
                negated=negated,
                final_score=final_score,
            )
        )
    return word_scores


def label_from_score(score: float, positive_threshold: float = 0.5, negative_threshold: float = -0.5) -> str:
    if score >= positive_threshold:
        return "positive"
    if score <= negative_threshold:
        return "negative"
    return "neutral"


def analyze_text(
    text: str,
    stopwords: set[str] | None = None,
    sentiment_lexicon: dict[str, float] | None = None,
    degree_words: dict[str, float] | None = None,
    negation_words: set[str] | None = None,
    negation_window: int = DEFAULT_NEGATION_WINDOW,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    stopwords = stopwords or load_stopwords()
    sentiment_lexicon = sentiment_lexicon or load_sentiment_lexicon()
    degree_words = degree_words or load_degree_words()
    negation_words = negation_words or load_negation_words()

    tokens = tokenize_text(text)
    filtered_tokens = filter_stopwords(tokens, stopwords)
    keywords = extract_keywords(filtered_tokens, top_k=top_k)
    word_scores = compute_word_sentiment_scores(
        tokens=filtered_tokens,
        sentiment_lexicon=sentiment_lexicon,
        degree_words=degree_words,
        negation_words=negation_words,
        negation_window=negation_window,
    )
    sentence_score = float(sum(item.final_score for item in word_scores))

    return {
        "text": normalize_text(text),
        "tokens": tokens,
        "filtered_tokens": filtered_tokens,
        "keywords": keywords,
        "word_scores": [item.to_dict() for item in word_scores],
        "sentiment_word_count": len(word_scores),
        "sentence_score": sentence_score,
        "label": label_from_score(sentence_score),
    }


def load_movie_review_dataset(path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    dataframe = pd.read_csv(path)
    if TEXT_COLUMN not in dataframe.columns:
        raise ValueError(f"CSV 缺少文本列: {TEXT_COLUMN}")
    dataframe = dataframe[[TEXT_COLUMN]].dropna().reset_index(drop=True)
    dataframe[TEXT_COLUMN] = dataframe[TEXT_COLUMN].astype(str).map(normalize_text)
    return dataframe


def analyze_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    stopwords_path: Path = DEFAULT_STOPWORDS_PATH,
    use_tfidf_keywords: bool = False,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    stopwords = load_stopwords(stopwords_path)
    sentiment_lexicon = load_sentiment_lexicon()
    degree_words = load_degree_words()
    negation_words = load_negation_words()
    dataframe = load_movie_review_dataset(dataset_path)

    analyses = [
        analyze_text(
            text=row[TEXT_COLUMN],
            stopwords=stopwords,
            sentiment_lexicon=sentiment_lexicon,
            degree_words=degree_words,
            negation_words=negation_words,
            top_k=top_k,
        )
        for _, row in dataframe.iterrows()
    ]

    filtered_corpus = [" ".join(item["filtered_tokens"]) for item in analyses if item["filtered_tokens"]]
    if use_tfidf_keywords:
        corpus_keywords = extract_tfidf_keywords(filtered_corpus, top_k=top_k)
    else:
        all_tokens = [token for item in analyses for token in item["filtered_tokens"]]
        corpus_keywords = extract_keywords(all_tokens, top_k=top_k)

    sentence_scores = [item["sentence_score"] for item in analyses]
    label_counter = Counter(item["label"] for item in analyses)

    return {
        "dataset_path": str(dataset_path),
        "row_count": len(analyses),
        "text_column": TEXT_COLUMN,
        "score_summary": {
            "mean": float(sum(sentence_scores) / len(sentence_scores)) if sentence_scores else 0.0,
            "max": float(max(sentence_scores)) if sentence_scores else 0.0,
            "min": float(min(sentence_scores)) if sentence_scores else 0.0,
            "std": float(pd.Series(sentence_scores).std(ddof=0)) if sentence_scores else 0.0,
        },
        "label_distribution": dict(label_counter),
        "corpus_keywords": corpus_keywords,
        "samples": analyses,
    }


def save_dataset_analysis(result: dict[str, Any], output_path: Path = DEFAULT_OUTPUT_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)


def main() -> None:
    result = analyze_dataset()
    save_dataset_analysis(result)
    print(f"分析完成，共 {result['row_count']} 条文本，结果已保存到 {DEFAULT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
