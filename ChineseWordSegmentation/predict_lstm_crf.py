"""
BiLSTM + CRF 分词推理脚本

对 flightnews.txt 进行分词，并评估结果
- 使用 thulac 作为参考标准
- 保存结果到 results 文件夹
"""

import os
import re
import json
import torch
from collections import Counter
from tqdm import tqdm

import thulac

from lstm_crf import (
    BiLSTM_CRF, CharTokenizer, IDX_TO_TAG, bmes_to_words
)

# 停用词文件
STOPWORD_FILE = r'e:\NLP_wjm\1\实训专题1\stopword.txt'


def load_stopwords(stopword_path):
    """加载停用词"""
    with open(stopword_path, 'r', encoding='utf-8') as f:
        return set(line.strip() for line in f)


def segment_sentence(model, sentence, tokenizer, device, max_length=128):
    """对单个句子进行分词"""
    model.eval()

    chars = list(sentence)
    char_indices = tokenizer.encode(chars, max_length=max_length)
    char_tensor = torch.tensor([char_indices], dtype=torch.long).to(device)

    with torch.no_grad():
        tag_indices = model.decode(char_tensor)[0]

    tag_indices = tag_indices[:len(chars)]
    tags = [IDX_TO_TAG[idx] for idx in tag_indices]
    words = bmes_to_words(chars, tags)

    return words


def segment_text(model, text, tokenizer, device, max_length=128):
    """对整段文本进行分词"""
    sentences = re.split(r'([。！？；：、，,\.!?:;])', text)
    result = []

    for i in range(0, len(sentences) - 1, 2):
        sentence = sentences[i]
        punctuation = sentences[i + 1] if i + 1 < len(sentences) else ''

        if sentence.strip():
            words = segment_sentence(model, sentence, tokenizer, device, max_length)
            result.append(' '.join(words) + punctuation)
        else:
            result.append(punctuation)

    return ''.join(result)


def get_thulac_segmentation(texts, user_dict=None):
    """
    使用 thulac 进行分词

    Args:
        texts: 文本列表
        user_dict: 用户词典路径（可选）

    Returns:
        分词结果列表（空格分隔）
    """
    print("Running thulac segmentation...")
    thu = thulac.thulac(seg_only=True, user_dict=user_dict)

    results = []
    for text in tqdm(texts, desc="Thulac"):
        if text.strip():
            result = thu.cut(text, text=True)
            results.append(result)
        else:
            results.append('')

    return results


def get_word_frequency(segmented_texts, stopwords=None, top_n=10):
    """
    统计词频（过滤停用词和单字词）

    Args:
        segmented_texts: 分词后的文本列表（空格分隔）
        stopwords: 停用词集合（可选）
        top_n: 返回前 N 个高频词

    Returns:
        Counter 对象
    """
    if stopwords is None:
        stopwords = set()

    word_counter = Counter()
    for text in segmented_texts:
        words = text.split()
        for word in words:
            # 过滤：停用词、单字词、空字符串
            if word and len(word) > 1 and word not in stopwords:
                word_counter[word] += 1

    return word_counter


def format_frequency_report(word_counter, top_n=10, model_name="BiLSTM-CRF"):
    """格式化词频报告"""
    lines = []
    lines.append(f"# 高频词统计 (使用{model_name})")
    lines.append(f"# 统计词数: 前{top_n}位")
    lines.append("=" * 60)
    lines.append("")

    for i, (word, count) in enumerate(word_counter.most_common(top_n), 1):
        lines.append(f" {i}. {word}: {count}")

    lines.append("")
    lines.append("=" * 60)
    lines.append(f"# 共统计到 {len(word_counter)} 个不同词汇")

    return '\n'.join(lines)


def evaluate_segmentation(pred_words, ref_words):
    """
    评估分词结果 - 使用位置感知比较（参考hmm_segmentation.py）

    Args:
        pred_words: 预测的分词列表
        ref_words: 参考的分词列表

    Returns:
        P, R, F1, correct, pred_total, ref_total
    """
    pred_set = set()
    gold_set = set()

    pos = 0
    for word in pred_words:
        if word:
            pred_set.add((pos, pos + len(word), word))
            pos += len(word)

    pos = 0
    for word in ref_words:
        if word:
            gold_set.add((pos, pos + len(word), word))
            pos += len(word)

    correct = len(pred_set & gold_set)
    pred_total = len(pred_set)
    gold_total = len(gold_set)

    precision = correct / pred_total if pred_total > 0 else 0
    recall = correct / gold_total if gold_total > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return precision, recall, f1, correct, pred_total, gold_total


def format_evaluation_report(model_name, p, r, f1, correct, pred_total, ref_total,
                              reference_name="thulac", test_file=""):
    """格式化评估报告"""
    lines = []
    lines.append("=" * 66)
    lines.append("Word Segmentation Evaluation Report")
    lines.append("=" * 66)
    lines.append(f"")
    lines.append(f"Model: {model_name}")
    lines.append(f"Reference segmenter: {reference_name}")
    if test_file:
        lines.append(f"Test file: {test_file}")
    lines.append(f"Lines processed: {correct // 10}")  # 估算
    lines.append("")
    lines.append("-" * 66)
    lines.append(f"{model_name} Evaluation Results (vs {reference_name} as reference)")
    lines.append("-" * 66)
    lines.append(f"  Precision: {p:.2f}%")
    lines.append(f"  Recall:    {r:.2f}%")
    lines.append(f"  F1 Score: {f1:.2f}%")
    lines.append("")
    lines.append(f"  Correct words: {correct}")
    lines.append(f"  {model_name} total: {pred_total}")
    lines.append(f"  {reference_name} total: {ref_total}")
    lines.append("")
    lines.append("=" * 66)

    return '\n'.join(lines)


def main():
    """主函数"""
    # 路径配置
    DATA_DIR = r'e:\NLP_wjm\1'
    MODEL_DIR = r'e:\NLP_wjm\1\model'
    RESULTS_DIR = r'e:\NLP_wjm\1\results'
    RESULTS_TOP10_DIR = r'e:\NLP_wjm\1\results_top10'
    RESULTS_EVAL_DIR = r'e:\NLP_wjm\1\results_eval'

    VOCAB_FILE = os.path.join(MODEL_DIR, r'lstm_crf_v4.json')
    MODEL_FILE = os.path.join(MODEL_DIR, r'lstm_crf_v4.pt')
    TEST_FILE = os.path.join(DATA_DIR, r'实训专题1\flightnews.txt')

    # 输出文件
    LSTM_RESULT_FILE = os.path.join(RESULTS_DIR, r'_lstm_crf_v4.txt')
    LSTM_TOP10_FILE = os.path.join(RESULTS_TOP10_DIR, r'_lstm_crf_v4.txt')
    LSTM_EVAL_FILE = os.path.join(RESULTS_EVAL_DIR, r'_lstm_crf_to_v4.txt')

    # 参数
    MAX_LENGTH = 128
    TOP_N = 10

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 创建结果目录
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_TOP10_DIR, exist_ok=True)
    os.makedirs(RESULTS_EVAL_DIR, exist_ok=True)

    # 加载测试数据
    print(f"\nLoading test data from {TEST_FILE}...")
    with open(TEST_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        test_lines = f.readlines()

    test_lines = [line.strip() for line in test_lines if line.strip()]
    print(f"Loaded {len(test_lines)} test lines")

    # 加载停用词
    print(f"\nLoading stopwords from {STOPWORD_FILE}...")
    stopwords = load_stopwords(STOPWORD_FILE)
    print(f"Loaded {len(stopwords)} stopwords")

    # ========== 1. 使用 thulac 生成分词结果（参考标准）==========
    print("\n" + "=" * 60)
    print("Step 1: Generating reference segmentation (thulac)...")
    print("=" * 60)

    thulac_results = get_thulac_segmentation(test_lines)

    # 保存 thulac 结果
    thulac_file = os.path.join(RESULTS_DIR, 'thulac_flightnews_full.txt')
    with open(thulac_file, 'w', encoding='utf-8') as f:
        for line in thulac_results:
            f.write(line + '\n')
    print(f"Thulac results saved to {thulac_file}")

    # ========== 2. 加载 BiLSTM-CRF 模型并分词 ==========
    print("\n" + "=" * 60)
    print("Step 2: Loading BiLSTM-CRF model...")
    print("=" * 60)

    # 加载词表
    tokenizer = CharTokenizer()
    tokenizer.load(VOCAB_FILE)
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # 检查模型是否存在
    if not os.path.exists(MODEL_FILE):
        print(f"\nModel not found at {MODEL_FILE}")
        print("Please run train_lstm_crf.py first to train the model!")
        return

    # 加载模型
    model = BiLSTM_CRF(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=128,
        hidden_dim=256,  
        num_layers=1,  
        dropout=0.2
    )

    checkpoint = torch.load(MODEL_FILE, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(f"Model loaded from {MODEL_FILE}")

    # 分词
    print("\nRunning BiLSTM-CRF segmentation...")
    lstm_results = []

    for line in tqdm(test_lines, desc="BiLSTM-CRF"):
        segmented = segment_text(model, line, tokenizer, device, MAX_LENGTH)
        lstm_results.append(segmented)

    # 保存完整结果
    with open(LSTM_RESULT_FILE, 'w', encoding='utf-8') as f:
        for line in lstm_results:
            f.write(line + '\n')
    print(f"BiLSTM-CRF results saved to {LSTM_RESULT_FILE}")

    # ========== 3. 词频统计（Top 10）==========
    print("\n" + "=" * 60)
    print("Step 3: Word frequency analysis...")
    print("=" * 60)

    # BiLSTM-CRF 词频
    lstm_word_freq = get_word_frequency(lstm_results, stopwords=stopwords, top_n=TOP_N)
    lstm_freq_report = format_frequency_report(lstm_word_freq, TOP_N, "BiLSTM-CRF")
    with open(LSTM_TOP10_FILE, 'w', encoding='utf-8') as f:
        f.write(lstm_freq_report)
    print(f"BiLSTM-CRF top {TOP_N} words saved to {LSTM_TOP10_FILE}")

    # Thulac 词频（对比）
    thulac_word_freq = get_word_frequency(thulac_results, stopwords=stopwords, top_n=TOP_N)
    thulac_freq_report = format_frequency_report(thulac_word_freq, TOP_N, "thulac")
    thulac_top10_file = os.path.join(RESULTS_TOP10_DIR, 'thulac_flightnews_top10.txt')
    with open(thulac_top10_file, 'w', encoding='utf-8') as f:
        f.write(thulac_freq_report)
    print(f"Thulac top {TOP_N} words saved to {thulac_top10_file}")

    # ========== 4. 评估（逐行比较）==========
    print("\n" + "=" * 60)
    print("Step 4: Evaluation (BiLSTM-CRF vs thulac)...")
    print("=" * 60)

    total_correct = 0
    total_pred = 0
    total_gold = 0
    line_count = 0

    for pred_seg, gold_seg in zip(lstm_results, thulac_results):
        pred_words = pred_seg.split()
        gold_words = gold_seg.split()
        p, r, f1, correct, pred_t, gold_t = evaluate_segmentation(pred_words, gold_words)
        total_correct += correct
        total_pred += pred_t
        total_gold += gold_t
        line_count += 1

    precision = total_correct / total_pred if total_pred > 0 else 0
    recall = total_correct / total_gold if total_gold > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    eval_report = format_evaluation_report(
        "BiLSTM-CRF", precision * 100, recall * 100, f1 * 100, total_correct, total_pred, total_gold,
        reference_name="thulac", test_file=TEST_FILE
    )

    with open(LSTM_EVAL_FILE, 'w', encoding='utf-8') as f:
        f.write(eval_report)
    print(f"Evaluation report saved to {LSTM_EVAL_FILE}")

    # ========== 5. 显示结果 ==========
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    print("\n" + eval_report)

    print("\n" + "-" * 60)
    print("Top 10 Words Comparison:")
    print("-" * 60)
    print(f"\n{'Rank':<6}{'BiLSTM-CRF':<20}{'thulac':<20}")
    print("-" * 60)
    for i in range(TOP_N):
        lstm_word = lstm_word_freq.most_common()[i] if i < len(lstm_word_freq) else ('-', '-')
        thulac_word = thulac_word_freq.most_common()[i] if i < len(thulac_word_freq) else ('-', '-')
        print(f"{i+1:<6}{lstm_word[0]:<12}{lstm_word[1]:<8}{thulac_word[0]:<12}{thulac_word[1]}")

    print("\n" + "=" * 60)
    print("Sample Segmentation Results:")
    print("=" * 60)

    for i in range(min(3, len(test_lines))):
        print(f"\n[{i+1}] 原文: {test_lines[i][:60]}...")
        print(f"    BiLSTM: {lstm_results[i][:60]}...")
        print(f"    thulac: {thulac_results[i][:60]}...")

    print("\n" + "=" * 60)
    print("FILES SAVED:")
    print("=" * 60)
    print(f"  Model:     {MODEL_FILE}")
    print(f"  Results:  {LSTM_RESULT_FILE}")
    print(f"  Top10:    {LSTM_TOP10_FILE}")
    print(f"  Eval:     {LSTM_EVAL_FILE}")
    print("=" * 60)


if __name__ == '__main__':
    main()
