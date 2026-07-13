from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from lexicon_sentiment import analyze_text

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR / "sample.txt"
RESULT_PATH = BASE_DIR / "sample_results.json"
LABEL_MAP = {0: "negative", 1: "positive"}
MAX_LENGTH = 192


def load_sample_text(path: Path = SAMPLE_PATH) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"sample 文件为空: {path}")
    return text


def resolve_best_checkpoint(checkpoints_root: Path) -> tuple[int, Path]:
    """从 checkpoints 目录中找 loss 最小的 checkpoint，返回 (step, path)。"""
    if not checkpoints_root.exists():
        raise FileNotFoundError(f"checkpoints 目录不存在: {checkpoints_root}")

    candidates = sorted(
        (d for d in checkpoints_root.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")),
        key=lambda d: int(d.name.split("-", 1)[1]),
    )
    if not candidates:
        raise FileNotFoundError(f"目录下没有任何 checkpoint-<step>: {checkpoints_root}")

    best_step = None
    best_loss = float("inf")
    best_path = None
    for ckpt_dir in candidates:
        eval_dir = ckpt_dir.parent.parent / "evaluations" / ckpt_dir.name
        metrics_file = eval_dir / "metrics.json"
        if metrics_file.exists():
            try:
                data = json.loads(metrics_file.read_text(encoding="utf-8"))
                loss = data.get("metrics", {}).get("eval_loss", float("inf"))
                if loss < best_loss:
                    best_loss = loss
                    best_step = int(ckpt_dir.name.split("-", 1)[1])
                    best_path = ckpt_dir
            except Exception:
                pass
        if best_path is None:
            if best_step is None or int(ckpt_dir.name.split("-", 1)[1]) > best_step:
                best_step = int(ckpt_dir.name.split("-", 1)[1])
                best_path = ckpt_dir

    print(f"  自动选择: step={best_step}, eval_loss={best_loss:.6f if best_loss != float('inf') else 'N/A'}, path={best_path}")
    return best_step, best_path


def resolve_checkpoint_path(input_path: Path) -> Path:
    """支持传入 checkpoint 目录、evaluations 目录，或 checkpoints 父目录，自动定位模型权重目录。"""
    # 已经是 checkpoints 下的 checkpoint-<step> 目录
    if input_path.name.startswith("checkpoint-") and (input_path / "config.json").exists():
        return input_path

    # 已经是 checkpoints 父目录（含 v1_output/v2_output/v3_outputs），找到 loss 最小的 checkpoint
    checkpoints_root = input_path / "checkpoints"
    if checkpoints_root.exists():
        _, best = resolve_best_checkpoint(checkpoints_root)
        return best

    # 指向 evaluations 下的目录，但缺少 config.json，尝试找同级 checkpoints
    parent = input_path.parent
    if (parent / "checkpoints" / input_path.name).exists():
        real_path = parent / "checkpoints" / input_path.name
        raise FileNotFoundError(
            f"evaluations 目录不含模型权重，请使用模型目录:\n  {real_path}"
        )

    raise FileNotFoundError(
        f"未找到模型权重 (config.json) 在: {input_path}\n"
        f"请确认传入的是 checkpoint-<step> 目录，而非 evaluations 目录。"
    )


def predict_with_bert(text: str, checkpoint_path: Path) -> dict[str, Any]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"路径不存在: {checkpoint_path}。"
            "请通过 --bert-checkpoint 指定一个 checkpoint-<step> 目录。"
        )

    config_path = checkpoint_path / "config.json"
    if not config_path.exists():
        checkpoint_path = resolve_checkpoint_path(checkpoint_path)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
    model.eval()

    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    with torch.no_grad():
        logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

    pred_index = int(torch.argmax(probabilities).item())
    return {
        "label_index": pred_index,
        "label": LABEL_MAP[pred_index],
        "negative_probability": float(probabilities[0].item()),
        "positive_probability": float(probabilities[1].item()),
    }


def run_sample_analysis(sample_path: Path, bert_checkpoint_path: Path) -> dict[str, Any]:
    text = load_sample_text(sample_path)
    lexicon_result = analyze_text(text)
    bert_result = predict_with_bert(text, bert_checkpoint_path)
    return {
        "text": text,
        "lexicon_sentiment": lexicon_result,
        "bert_sentiment": bert_result,
    }


def save_result(result: dict[str, Any], output_path: Path) -> None:
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用分词词典法和微调 BERT 对 sample 文本进行情感分析"
    )
    parser.add_argument("--sample-path", type=Path, default=SAMPLE_PATH,
                        help="待分析的文本文件路径")
    parser.add_argument("--bert-checkpoint", type=Path,
                        help="微调 BERT 的 checkpoint-<step> 目录路径")
    parser.add_argument("--best", type=Path,
                        help="直接指定 output 版本目录（如 v3_outputs），自动选 eval_loss 最小的 checkpoint")
    parser.add_argument("--output-path", type=Path, default=RESULT_PATH,
                        help="结果 JSON 输出路径")
    args = parser.parse_args()

    if args.best:
        if args.bert_checkpoint:
            parser.error("--best 和 --bert-checkpoint 不能同时使用")
        checkpoints_root = args.best / "checkpoints"
        _, resolved = resolve_best_checkpoint(checkpoints_root)
        bert_checkpoint_path = resolved
    elif args.bert_checkpoint:
        bert_checkpoint_path = args.bert_checkpoint
    else:
        parser.error("必须指定 --bert-checkpoint <checkpoint-dir> 或 --best <output-dir>")

    return args, bert_checkpoint_path


def main() -> None:
    args, bert_checkpoint_path = parse_args()
    result = run_sample_analysis(args.sample_path, bert_checkpoint_path)
    save_result(result, args.output_path)

    print("=== 分词词典法结果 ===")
    print(json.dumps(result["lexicon_sentiment"], ensure_ascii=False, indent=2))
    print("\n=== BERT 分类结果 ===")
    print(json.dumps(result["bert_sentiment"], ensure_ascii=False, indent=2))
    print(f"\n结果已保存到: {args.output_path}")


if __name__ == "__main__":
    main()
