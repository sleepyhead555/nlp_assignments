"""
HMM-based Chinese Word Segmentation and High-Frequency Word Extraction

This script implements:
1. HMM training to get initial, transition, and emission probabilities
2. Viterbi algorithm for optimal state sequence finding
3. Chinese word segmentation using the trained HMM model
4. High-frequency word extraction from segmented text
5. jieba as an alternative segmenter
6. thulac as reference segmenter for evaluation
7. Evaluation: compare HMM and jieba against thulac
"""

import json
import re
import sys
import os
import argparse
import math
from collections import defaultdict

# Force UTF-8 encoding for console output
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ============================================================
# SEGMENTER SWITCH: Set to True to use jieba, False to use HMM
# ============================================================
USE_JIEBA = False  # jieba开关

# Try to import jieba
try:
    import jieba
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False
    print("Warning: jieba is not installed.")

# Try to import thulac
try:
    import thulac
    THULAC_AVAILABLE = True
    print("thulac is available - will be used as reference for evaluation.")
except ImportError:
    THULAC_AVAILABLE = False
    print("Warning: thulac is not installed. Run: pip install thulac")

# HMM State definitions: B=Begin, M=Middle, E=End, S=Single
STATES = ['B', 'M', 'E', 'S']
STATE_TRANSITIONS = {
    'B': ['E', 'M'],
    'M': ['E', 'M'],
    'S': ['B', 'S'],
    'E': ['B', 'S']
}
INITIAL_STATES = ['B', 'S']
ALPHA = 0.1


def get_tags(word):
    """Generate HMM tags for a given word"""
    if len(word) == 1:
        return ['S']
    else:
        return ['B'] + ['M'] * (len(word) - 2) + ['E']


def train(corpus_path, model_path):
    """
    Train HMM model from corpus and save to JSON file.
    """
    # Counters for probabilities
    init_counts = defaultdict(int)
    trans_counts = defaultdict(lambda: defaultdict(int))
    emit_counts = defaultdict(lambda: defaultdict(int))
    state_counts = defaultdict(int)

    print(f"Training HMM model from {corpus_path}...")

    for encoding in ['utf-8', 'gbk', 'gb2312', 'gb18030', 'iso-8859-1']:
        try:
            with open(corpus_path, 'r', encoding=encoding) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    words = line.split()

                    for word in words:
                        if not word:
                            continue

                        tags = get_tags(word)

                        if tags:
                            init_counts[tags[0]] += 1
                            state_counts[tags[0]] += 1

                        for i, (char, tag) in enumerate(zip(word, tags)):
                            emit_counts[tag][char] += 1

                            if i > 0:
                                prev_tag = tags[i - 1]
                                trans_counts[prev_tag][tag] += 1

            break
        except UnicodeDecodeError:
            continue

    # Calculate probabilities
    model = {
        'init_prob': {},
        'trans_prob': {},
        'emit_prob': {},
        'alpha': ALPHA
    }

    # Initial probabilities P(state)
    total_init = sum(init_counts.values()) + len(STATES) * ALPHA
    for state in STATES:
        prob = (init_counts[state] + ALPHA) / total_init
        model['init_prob'][state] = math.log(prob) if prob > 0 else -100

    # Transition probabilities P(current_state | prev_state)
    for prev_state in STATES:
        total_trans = state_counts[prev_state] + len(STATES) * ALPHA
        model['trans_prob'][prev_state] = {}
        for curr_state in STATE_TRANSITIONS.get(prev_state, STATES):
            prob = (trans_counts[prev_state][curr_state] + ALPHA) / total_trans
            model['trans_prob'][prev_state][curr_state] = math.log(prob) if prob > 0 else -100

    # Emission probabilities P(observation | state)
    for state in STATES:
        total_emit = sum(emit_counts[state].values()) + ALPHA * 65535
        model['emit_prob'][state] = {}
        for char, count in emit_counts[state].items():
            prob = (count + ALPHA) / total_emit
            model['emit_prob'][state][char] = math.log(prob) if prob > 0 else -100

    with open(model_path, 'w', encoding='utf-8') as f:
        json.dump(model, f, ensure_ascii=False, indent=2)

    print(f"Model saved to {model_path}")
    return model


def load_model(model_path):
    """Load trained HMM model from JSON file"""
    print(f"Loading model from: {model_path}")
    with open(model_path, 'r', encoding='utf-8') as f:
        model = json.load(f)

    print(f"  - Initial states: {list(model['init_prob'].keys())}")
    print(f"  - Total states: {len(model['init_prob'])}")
    print("Model loaded successfully!")
    return model


def read_file_with_encoding(file_path):
    """Read file with automatic encoding detection"""
    for encoding in ['utf-8', 'gbk', 'gb2312', 'gb18030', 'iso-8859-1']:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    return ""


def viterbi(obs, model):
    """
    Viterbi algorithm to find the optimal state sequence.
    Uses log probabilities to avoid numerical underflow.
    """
    init_prob = model['init_prob']
    trans_prob = model['trans_prob']
    emit_prob = model['emit_prob']

    V = [{}]
    path = {}

    # Initialize: only consider valid initial states (B, S)
    for state in INITIAL_STATES:
        init = init_prob.get(state, -100)
        emit = emit_prob.get(state, {}).get(obs[0], -10)
        V[0][state] = init + emit
        path[state] = [state]

    # Set invalid initial states (M, E) to negative infinity
    for state in ['M', 'E']:
        V[0][state] = float('-inf')

    # Dynamic programming
    for t in range(1, len(obs)):
        V.append({})
        new_path = {}

        for curr_state in STATES:
            best_prob = float('-inf')
            best_prev_state = None

            for prev_state in V[t - 1].keys():
                if V[t - 1][prev_state] == float('-inf'):
                    continue

                trans = trans_prob.get(prev_state, {}).get(curr_state, -100)
                emit = emit_prob.get(curr_state, {}).get(obs[t], -10)
                prob = V[t - 1][prev_state] + trans + emit

                if prob > best_prob:
                    best_prob = prob
                    best_prev_state = prev_state

            V[t][curr_state] = best_prob
            if best_prev_state is not None:
                new_path[curr_state] = path[best_prev_state] + [curr_state]
            else:
                new_path[curr_state] = [curr_state]
        path = new_path

    best_final_state = max(V[-1], key=V[-1].get)
    return path[best_final_state]


def cut(text, model):
    """
    Segment Chinese text using the trained HMM model.
    """
    text = re.sub(r'[^\u4e00-\u9fa5]', '', text)

    if not text:
        return []

    obs = list(text)
    states = viterbi(obs, model)

    words = []
    current_word = []

    for i, (char, state) in enumerate(zip(obs, states)):
        current_word.append(char)

        if state == 'E' or state == 'S':
            words.append(''.join(current_word))
            current_word = []

    if current_word:
        words.append(''.join(current_word))

    return words


def load_stopwords(stopword_path):
    """Load stopwords from file"""
    with open(stopword_path, 'r', encoding='utf-8') as f:
        return set(line.strip() for line in f)


def segment_text(text, model):
    """
    Segment Chinese text using either HMM or jieba based on USE_JIEBA setting.
    """
    if USE_JIEBA and JIEBA_AVAILABLE:
        return list(jieba.cut(text))
    else:
        return cut(text, model)


def segment_with_thulac(text, seg):
    """Segment Chinese text using thulac."""
    result = seg.cut(text)
    return [word for word, _ in result]


def segment_sentence(segmenter_name, text, model=None, thulac_seg=None):
    """Segment text with specified segmenter."""
    if segmenter_name == 'HMM':
        return cut(text, model)
    elif segmenter_name == 'jieba':
        return list(jieba.cut(text))
    elif segmenter_name == 'thulac':
        return segment_with_thulac(text, thulac_seg)
    return []


def words_to_set(words):
    """Convert word list to a set of (start_pos, end_pos, word) for position-aware comparison."""
    result = set()
    pos = 0
    for word in words:
        if word:
            result.add((pos, pos + len(word), word))
            pos += len(word)
    return result


def calculate_prf(pred_words, gold_words):
    """Calculate Precision, Recall, and F1-score."""
    pred_set = set()
    gold_set = set()

    pos = 0
    for word in pred_words:
        if word:
            pred_set.add((pos, pos + len(word), word))
            pos += len(word)

    pos = 0
    for word in gold_words:
        if word:
            gold_set.add((pos, pos + len(word), word))
            pos += len(word)

    correct = len(pred_set & gold_set)
    pred_total = len(pred_set)
    gold_total = len(gold_set)

    precision = correct / pred_total if pred_total > 0 else 0.0
    recall = correct / gold_total if gold_total > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'correct': correct,
        'pred_total': pred_total,
        'gold_total': gold_total
    }


def evaluate_segmenter(test_file, segmenter_name, model, thulac_seg=None, reference_gold=None):
    """Evaluate a segmenter against a reference (gold standard or thulac)."""
    total_correct = 0
    total_pred = 0
    total_gold = 0
    line_count = 0
    error_lines = []

    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if segmenter_name == 'HMM':
                clean_line = re.sub(r'[^\u4e00-\u9fa5]', '', line)
                if not clean_line:
                    continue
                pred_words = cut(clean_line, model)
                if reference_gold:
                    gold_words = [w for w in reference_gold[line_count] if w]
                else:
                    gold_words = segment_with_thulac(clean_line, thulac_seg) if thulac_seg else []
            elif segmenter_name == 'jieba':
                pred_words = list(jieba.cut(line))
                gold_words = reference_gold[line_count] if reference_gold else segment_with_thulac(line, thulac_seg)
            else:
                pred_words = segment_with_thulac(line, thulac_seg)
                gold_words = pred_words

            result = calculate_prf(pred_words, gold_words)

            total_correct += result['correct']
            total_pred += result['pred_total']
            total_gold += result['gold_total']

            if result['correct'] != result['pred_total']:
                error_lines.append({
                    'line': line_count + 1,
                    'pred': pred_words,
                    'gold': gold_words,
                    'correct': result['correct'],
                    'pred_total': result['pred_total']
                })

            line_count += 1

    precision = total_correct / total_pred if total_pred > 0 else 0.0
    recall = total_correct / total_gold if total_gold > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'correct': total_correct,
        'pred_total': total_pred,
        'gold_total': total_gold,
        'line_count': line_count,
        'error_lines': error_lines[:10]
    }


def run_evaluation(flight_news, model, eval_output_file=None):
    """Run evaluation comparing HMM (and optionally jieba) against thulac."""
    print("\n" + "=" * 70)
    print("Word Segmentation Evaluation")
    print("Reference segmenter: thulac")
    print("=" * 70)

    if not THULAC_AVAILABLE:
        print("ERROR: thulac is not available. Please install it first:")
        print("  pip install thulac")
        return

    print("\nInitializing thulac...")
    try:
        thulac_seg = thulac.thulac(seg_only=True)
        print("thulac initialized.")
    except Exception as e:
        print(f"Error initializing thulac: {e}")
        return

    print("\n" + "-" * 70)
    print("Generating reference segmentation with thulac...")
    thulac_results = []
    with open(flight_news, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            words = segment_with_thulac(line, thulac_seg)
            thulac_results.append(words)
    print(f"Reference segmentation completed for {len(thulac_results)} lines.")

    results_list = []
    use_jieba = USE_JIEBA and JIEBA_AVAILABLE

    # Evaluate HMM
    print("\n" + "-" * 70)
    print("Evaluating HMM segmenter against thulac...")
    hmm_results = evaluate_segmenter(flight_news, 'HMM', model, thulac_seg, thulac_results)

    print(f"\n{'='*70}")
    print("HMM Evaluation Results (vs thulac as reference)")
    print(f"{'='*70}")
    print(f"  Precision: {hmm_results['precision']*100:.2f}%")
    print(f"  Recall:    {hmm_results['recall']*100:.2f}%")
    print(f"  F1 Score: {hmm_results['f1']*100:.2f}%")
    print(f"\n  Correct words: {hmm_results['correct']}")
    print(f"  HMM total: {hmm_results['pred_total']}")
    print(f"  thulac total: {hmm_results['gold_total']}")
    print(f"  Lines processed: {hmm_results['line_count']}")
    results_list.append(('HMM', hmm_results))

    # Evaluate jieba
    if use_jieba:
        print("\n" + "-" * 70)
        print("Evaluating jieba segmenter against thulac...")
        jieba_results = evaluate_segmenter(flight_news, 'jieba', model, thulac_seg, thulac_results)

        print(f"\n{'='*70}")
        print("jieba Evaluation Results (vs thulac as reference)")
        print(f"{'='*70}")
        print(f"  Precision: {jieba_results['precision']*100:.2f}%")
        print(f"  Recall:    {jieba_results['recall']*100:.2f}%")
        print(f"  F1 Score: {jieba_results['f1']*100:.2f}%")
        print(f"\n  Correct words: {jieba_results['correct']}")
        print(f"  jieba total: {jieba_results['pred_total']}")
        print(f"  thulac total: {jieba_results['gold_total']}")
        print(f"  Lines processed: {jieba_results['line_count']}")
        results_list.append(('jieba', jieba_results))
    else:
        print("\n[Skipping jieba evaluation - USE_JIEBA is False]")

    # Summary comparison
    print("\n" + "=" * 70)
    print("Summary Comparison")
    print("=" * 70)
    print(f"{'Segmenter':<15} {'Precision':>12} {'Recall':>12} {'F1':>12}")
    print("-" * 70)
    for name, results in results_list:
        print(f"{name:<15} {results['precision']*100:>11.2f}% {results['recall']*100:>11.2f}% {results['f1']*100:>11.2f}%")
    print("=" * 70)

    # Save evaluation results
    if eval_output_file:
        eval_dir = os.path.dirname(eval_output_file)
        if eval_dir:
            os.makedirs(eval_dir, exist_ok=True)
        eval_output = eval_output_file
    else:
        eval_dir = r'e:\NLP_wjm\1\results_eval'
        os.makedirs(eval_dir, exist_ok=True)
        eval_output = rf'{eval_dir}\hmm_to_thulac.txt'

    with open(eval_output, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Word Segmentation Evaluation Report\n")
        f.write("=" * 70 + "\n\n")
        f.write("Reference segmenter: thulac\n")
        f.write(f"Test file: {flight_news}\n")
        f.write(f"Lines processed: {hmm_results['line_count']}\n\n")

        for name, results in results_list:
            f.write("-" * 70 + "\n")
            f.write(f"{name} Evaluation Results\n")
            f.write("-" * 70 + "\n")
            f.write(f"  Precision: {results['precision']*100:.2f}%\n")
            f.write(f"  Recall:    {results['recall']*100:.2f}%\n")
            f.write(f"  F1 Score: {results['f1']*100:.2f}%\n\n")
            f.write(f"  Correct words: {results['correct']}\n")
            f.write(f"  {name} total: {results['pred_total']}\n")
            f.write(f"  thulac total: {results['gold_total']}\n\n")

        f.write("=" * 70 + "\n")
        f.write("Summary Comparison\n")
        f.write("=" * 70 + "\n")
        f.write(f"{'Segmenter':<15} {'Precision':>12} {'Recall':>12} {'F1':>12}\n")
        f.write("-" * 70 + "\n")
        for name, results in results_list:
            f.write(f"{name:<15} {results['precision']*100:>11.2f}% {results['recall']*100:>11.2f}% {results['f1']*100:>11.2f}%\n")
        f.write("=" * 70 + "\n")

    print(f"\nEvaluation results saved to: {eval_output}")


def extract_high_frequency_words(text_path, stopword_path, model, top_n=10):
    """Extract high-frequency words from text using segmentation."""
    stopwords = load_stopwords(stopword_path)
    word_freq = defaultdict(int)

    segmenter_name = "jieba" if USE_JIEBA and JIEBA_AVAILABLE else "HMM"
    print(f"Processing text from {text_path}... (using {segmenter_name})")

    with open(text_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            words = segment_text(line, model)

            for word in words:
                if word and len(word) > 1 and word not in stopwords:
                    word_freq[word] += 1

    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    return sorted_words[:top_n]


def save_full_segmentation_results(text_path, output_path, model, stopword_path):
    """Save full segmentation results with word frequencies to file."""
    stopwords = load_stopwords(stopword_path)
    word_freq = defaultdict(int)

    segmenter_name = "jieba" if USE_JIEBA and JIEBA_AVAILABLE else "HMM"

    with open(text_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            words = segment_text(line, model)

            for word in words:
                if word and len(word) > 1 and word not in stopwords:
                    word_freq[word] += 1

    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)

    with open(output_path, 'w', encoding='utf-8') as f_out:
        f_out.write(f"# 词频统计 (使用{segmenter_name})\n")
        f_out.write(f"# 输入文件: {text_path}\n")
        f_out.write("=" * 60 + "\n\n")

        for i, (word, freq) in enumerate(sorted_words, 1):
            f_out.write(f"{i:4}. {word}: {freq}\n")

        f_out.write("\n" + "=" * 60 + "\n")
        f_out.write(f"# 共统计到 {len(word_freq)} 个不同词汇\n")


def save_high_frequency_words(text_path, stopword_path, output_path, model, top_n=10):
    """Extract and save high-frequency words from text."""
    stopwords = load_stopwords(stopword_path)
    word_freq = defaultdict(int)

    segmenter_name = "jieba" if USE_JIEBA and JIEBA_AVAILABLE else "HMM"

    with open(text_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            words = segment_text(line, model)

            for word in words:
                if word and len(word) > 1 and word not in stopwords:
                    word_freq[word] += 1

    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    top_words = sorted_words[:top_n]

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f"# 高频词统计 (使用{segmenter_name})\n")
        f.write(f"# 输入文件: {text_path}\n")
        f.write(f"# 统计词数: 前{top_n}位\n")
        f.write("=" * 60 + "\n\n")

        for i, (word, freq) in enumerate(top_words, 1):
            f.write(f"{i:2}. {word}: {freq}\n")

        f.write("\n" + "=" * 60 + "\n")
        f.write(f"# 共统计到 {len(word_freq)} 个不同词汇\n")


def main():
    """Main function with train/eval mode separation"""

    parser = argparse.ArgumentParser(description='HMM Chinese Word Segmentation')
    parser.add_argument('--mode', '-m', choices=['all', 'train', 'eval', 'load'],
                       default='eval', help='Mode: train, eval (default), all, or load')
    parser.add_argument('--train-corpus', '-t',
                       help='Training corpus path (used in train/all mode)')
    parser.add_argument('--test-corpus', '-i',
                       help='Test corpus path (used in eval/all mode). If not specified, uses train-corpus for evaluation.')
    parser.add_argument('--model', '-o',
                       help='Model file path. If not specified, auto-generated from training corpus name.')
    parser.add_argument('--stopwords', '-s',
                       default=r'e:\NLP_wjm\1\实训专题1\stopword.txt',
                       help='Stopwords file path')
    parser.add_argument('--jieba', action='store_true',
                       help='Use jieba instead of HMM for segmentation/evaluation')
    parser.add_argument('--no-eval', action='store_true',
                       help='Skip evaluation (only do segmentation and word extraction)')

    args = parser.parse_args()

    base_dir = r'e:\NLP_wjm\1'
    os.makedirs(rf'{base_dir}\results', exist_ok=True)
    os.makedirs(rf'{base_dir}\results_top10', exist_ok=True)
    os.makedirs(rf'{base_dir}\results_eval', exist_ok=True)

    use_jieba = args.jieba and JIEBA_AVAILABLE
    segmenter_name = "jieba" if use_jieba else "HMM"
    seg_suffix = "_jieba" if use_jieba else "_hmm"

    model_path = args.model
    train_corpus = args.train_corpus
    test_corpus = args.test_corpus

    if args.mode in ['all', 'train']:
        if not train_corpus:
            print("Error: --train-corpus is required in train/all mode")
            return
        if not model_path:
            corpus_name = os.path.splitext(os.path.basename(train_corpus))[0]
            model_path = rf'{base_dir}\icwb2-data\{corpus_name}_model.json'
    elif args.mode == 'eval':
        if not model_path:
            if train_corpus:
                corpus_name = os.path.splitext(os.path.basename(train_corpus))[0]
                model_path = rf'{base_dir}\icwb2-data\{corpus_name}_model.json'
            else:
                model_path = rf'{base_dir}\hmm_model.json'

    if not test_corpus:
        test_corpus = train_corpus

    model = None
    if args.mode in ['all', 'train']:
        print("=" * 60)
        print(f"{segmenter_name} Chinese Word Segmentation - Training Mode")
        print("=" * 60)

        print(f"\n[Training] Loading corpus from: {train_corpus}")
        model = train(train_corpus, model_path)
        print(f"[Training] Model saved to: {model_path}")
        print("[Training] Training completed!")

    if args.mode == 'train':
        print("\n[Training] Mode finished. Use '-m eval' to evaluate.")
        return

    if args.mode == 'load':
        print("=" * 60)
        print("HMM Model Loading Mode")
        print("=" * 60)
        model = load_model(model_path)
        print("\n[Load] Model loaded. Use '-m eval' to evaluate with this model.")
        return

    print("\n" + "=" * 60)
    if args.mode == 'eval':
        print(f"{segmenter_name} Chinese Word Segmentation - Evaluation Mode")
    else:
        print(f"{segmenter_name} Chinese Word Segmentation - Full Mode")
    print("=" * 60)

    if model is None:
        model = load_model(model_path)

    model_name = os.path.splitext(os.path.basename(model_path))[0]
    test_name = os.path.splitext(os.path.basename(test_corpus))[0]

    # Step 1: Save full segmentation results
    full_result_file = rf'{base_dir}\results\{seg_suffix}_{model_name}_{test_name}_full.txt'
    print(f"\n[Segmentation] Saving word frequency results...")
    save_full_segmentation_results(test_corpus, full_result_file, model, args.stopwords)
    print(f"[Segmentation] Results saved to: {full_result_file}")

    # Step 2: Extract and save high-frequency words
    fast_result_file = rf'{base_dir}\results_top10\{seg_suffix}_{model_name}_{test_name}_top10.txt'
    print(f"\n[High-Frequency] Extracting top words...")
    save_high_frequency_words(test_corpus, args.stopwords, fast_result_file, model, 10)
    print(f"[High-Frequency] Results saved to: {fast_result_file}")

    # Step 3: Print high-frequency words to console
    print("\n" + "=" * 60)
    print(f"Top 10 High-Frequency Words (using {segmenter_name}):")
    print("-" * 30)

    stopwords = load_stopwords(args.stopwords)
    word_freq = defaultdict(int)

    with open(test_corpus, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            words = segment_text(line, model)
            for word in words:
                if word and len(word) > 1 and word not in stopwords:
                    word_freq[word] += 1

    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:10]
    for i, (word, freq) in enumerate(sorted_words, 1):
        print(f"{i:2}. {word}: {freq}")

    # Step 4: Run evaluation
    if not args.no_eval and THULAC_AVAILABLE:
        print("\n" + "=" * 60)
        print("[Evaluation] Starting evaluation against thulac...")

        eval_output = rf'{base_dir}\results_eval\{seg_suffix}_{model_name}_to_{test_name}.txt'
        run_evaluation(test_corpus, model, eval_output)


if __name__ == "__main__":
    main()
