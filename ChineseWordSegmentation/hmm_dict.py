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
# 合法状态转移（已验证是正确的）
STATE_TRANSITIONS = {
    'B': ['E', 'M'],
    'M': ['E', 'M'],
    'S': ['B', 'S'],
    'E': ['B', 'S']
}
# 合法初始状态（只有 B 和 S 可以作为句子的开头）
INITIAL_STATES = ['B', 'S']
# Smooth parameter
ALPHA = 0.1


def get_tags(word):
    """Generate HMM tags for a given word"""
    if len(word) == 1:
        return ['S']
    else:
        return ['B'] + ['M'] * (len(word) - 2) + ['E']


def build_dict_from_corpus(corpus_path):
    """
    从语料库构建词典（用于最大正向匹配）

    Returns:
        dict: {word: frequency}
    """
    word_freq = defaultdict(int)

    for encoding in ['utf-8', 'gbk', 'gb2312', 'gb18030', 'iso-8859-1']:
        try:
            with open(corpus_path, 'r', encoding=encoding) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    words = line.split()
                    for word in words:
                        if word and len(word) >= 2:  # 只保留长度>=2的词
                            word_freq[word] += 1
            break
        except UnicodeDecodeError:
            continue

    return word_freq


def load_external_dict(dict_path, default_freq=10):
    """
    从外部文件加载高质量词典

    格式支持:
    - 每行一个词
    - 词 频率 (空格分隔)

    Args:
        dict_path: 外部词典文件路径
        default_freq: 默认频率（外部词典词会被认为更权威，给予较高默认频率）

    Returns:
        dict: {word: frequency}
    """
    word_freq = {}
    if not os.path.exists(dict_path):
        print(f"[Warning] External dictionary not found: {dict_path}")
        return word_freq

    # 外部词典通常是GBK编码
    for encoding in ['gbk', 'utf-8', 'gb2312', 'gb18030', 'iso-8859-1']:
        try:
            with open(dict_path, 'r', encoding=encoding) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    # 支持两种格式：单独一个词，或 "词 频率"
                    parts = line.split()
                    word = parts[0]
                    if len(word) >= 2:  # 只保留长度>=2的词
                        if len(parts) > 1:
                            try:
                                word_freq[word] = int(parts[1])
                            except ValueError:
                                word_freq[word] = default_freq
                        else:
                            word_freq[word] = default_freq  # 默认较高频率
            break
        except UnicodeDecodeError:
            continue

    return word_freq


def train(corpus_path, model_path, use_dict=True, min_word_freq=2, external_dict_path=None):
    """
    Train HMM model from corpus and save to JSON file.

    Args:
        corpus_path: Path to training corpus file
        model_path: Path to save the trained model
        use_dict: Whether to build dictionary from corpus
        min_word_freq: Minimum word frequency for dictionary
        external_dict_path: Path to external high-quality dictionary file

    Returns:
        Dictionary containing initial, transition, and emission probabilities
    """
    # Counters for probabilities
    init_counts = defaultdict(int)  # Initial state counts
    trans_counts = defaultdict(lambda: defaultdict(int))  # Transition counts
    emit_counts = defaultdict(lambda: defaultdict(int))  # Emission counts
    state_counts = defaultdict(int)  # Total state occurrences

    # Smooth parameter to avoid zero probabilities
    alpha = 0.1

    print(f"Training HMM model from {corpus_path}...")

    # Try different encodings
    for encoding in ['utf-8', 'gbk', 'gb2312', 'gb18030', 'iso-8859-1']:
        try:
            with open(corpus_path, 'r', encoding=encoding) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    # Split line into words (simple space-separated tokenization)
                    words = line.split()

                    # Process each word
                    for word in words:
                        if not word:
                            continue

                        # Get HMM tags for this word
                        tags = get_tags(word)

                        # Count initial state
                        if tags:
                            init_counts[tags[0]] += 1
                            state_counts[tags[0]] += 1

                        # Count transitions and emissions
                        for i, (char, tag) in enumerate(zip(word, tags)):
                            # Emission: state -> observation (character)
                            emit_counts[tag][char] += 1

                            # Transition: previous state -> current state
                            if i > 0:
                                prev_tag = tags[i - 1]
                                trans_counts[prev_tag][tag] += 1
                                
            break  # Successfully read file
        except UnicodeDecodeError:
            continue

    # Build dictionary from corpus and/or external dictionary
    word_dict = {}
    if use_dict:
        print("Building dictionary from corpus...")
        word_dict = build_dict_from_corpus(corpus_path)
        print(f"Corpus dictionary: {len(word_dict)} words")

        # 添加外部高质量词典（优先级高于语料库词典）
        if external_dict_path:
            print(f"Loading external dictionary: {external_dict_path}")
            ext_dict = load_external_dict(external_dict_path)
            if ext_dict:
                # 外部词典覆盖语料库词典（外部词典更权威）
                word_dict.update(ext_dict)
                print(f"External dictionary: {len(ext_dict)} words")

        # Filter by minimum frequency (仅对语料库词典生效，外部词典默认频率已为10)
        word_dict = {w: f for w, f in word_dict.items() if f >= min_word_freq}
        print(f"Final dictionary size: {len(word_dict)} words (min_freq={min_word_freq})")

    # Calculate probabilities
    model = {
        'init_prob': {},
        'trans_prob': {},
        'emit_prob': {},
        'alpha': ALPHA
    }

    # Total count for initial probabilities
    total_init = sum(init_counts.values()) + len(STATES) * ALPHA

    # Initial probabilities P(state) - 使用对数概率
    for state in STATES:
        prob = (init_counts[state] + ALPHA) / total_init
        model['init_prob'][state] = prob
        model['init_prob'][state] = math.log(prob) if prob > 0 else -100

    # Transition probabilities P(current_state | prev_state)
    # 关键修复：分母应该是 state_counts[prev_state]，不是转移计数总和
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

    # Add dictionary to model
    if word_dict:
        model['word_dict'] = word_dict

    # Save model to JSON
    with open(model_path, 'w', encoding='utf-8') as f:
        json.dump(model, f, ensure_ascii=False, indent=2)

    print(f"Model saved to {model_path}")
    return model


def load_model(model_path):
    """Load trained HMM model from JSON file"""
    print(f"Loading model from: {model_path}")
    with open(model_path, 'r', encoding='utf-8') as f:
        model = json.load(f)

    # Display model info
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
    使用对数概率避免数值下溢

    Args:
        obs: Observation sequence (list of characters)
        model: Trained HMM model

    Returns:
        List of states (B/M/E/S tags)
    """
    init_prob = model['init_prob']
    trans_prob = model['trans_prob']
    emit_prob = model['emit_prob']

    # Viterbi tables (使用对数概率)
    V = [{}]  # 概率表（对数）
    path = {}  # 路径表

    # 初始化：只考虑合法的初始状态 (B, S)
    for state in INITIAL_STATES:
        init = init_prob.get(state, -100)  # 对数概率
        emit = emit_prob.get(state, {}).get(obs[0], -10)  # 未登录字符的发射概率
        V[0][state] = init + emit
        path[state] = [state]

    # 对于非法初始状态（M, E），设为负无穷
    for state in ['M', 'E']:
        V[0][state] = float('-inf')

    # 动态规划
    for t in range(1, len(obs)):
        V.append({})
        new_path = {}

        for curr_state in STATES:
            best_prob = float('-inf')
            best_prev_state = None

            # 只考虑合法的前一状态
            valid_prev_states = list(V[t - 1].keys())

            for prev_state in valid_prev_states:
                # 跳过负无穷的状态
                if V[t - 1][prev_state] == float('-inf'):
                    continue

                # 获取转移概率（使用对数）
                trans = trans_prob.get(prev_state, {}).get(curr_state, -100)

                # 获取发射概率（使用对数）
                emit = emit_prob.get(curr_state, {}).get(obs[t], -10)

                # 对数概率相加（代替乘法）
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

    # 找到最佳最终状态
    best_final_state = max(V[-1], key=V[-1].get)
    return path[best_final_state]


def max_match(text, word_dict):
    """
    最大正向匹配分词 (Maximum Matching)

    Args:
        text: Chinese text to segment
        word_dict: Dictionary of words {word: freq}

    Returns:
        List of segmented words
    """
    if not text or not word_dict:
        return list(text)

    words = []
    i = 0
    text_len = len(text)

    while i < text_len:
        matched = False
        # 尝试从最长词开始匹配（最大匹配）
        for j in range(min(15, text_len - i), 0, -1):  # 限制最大长度15
            word = text[i:i + j]
            if word in word_dict:
                words.append(word)
                i += j
                matched = True
                break

        # 无法匹配，查词典或单字
        if not matched:
            # 先尝试2字词
            if i + 1 < text_len:
                word2 = text[i:i + 2]
                if word2 in word_dict:
                    words.append(word2)
                    i += 2
                    continue
            # 最后尝试单字
            words.append(text[i])
            i += 1

    return words


def hmm_cut(text, model):
    """
    纯HMM分词（无词典约束）

    Args:
        text: Chinese text to segment
        model: Trained HMM model

    Returns:
        List of segmented words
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


def cut_hmm_with_dict(text, model):
    """
    融合分词：词典匹配 + HMM
    改进策略：
    1. 使用最大正向匹配（FMM）做初步切分
    2. 词典匹配成功的词直接保留
    3. 对于词典无法匹配的单字/OOV片段，使用HMM处理
    4. 对边界进行优化，避免词典切分不当

    Args:
        text: Chinese text to segment
        model: Trained HMM model (包含word_dict)

    Returns:
        List of segmented words
    """
    text = re.sub(r'[^\u4e00-\u9fa5]', '', text)
    if not text:
        return []

    word_dict = model.get('word_dict', {})

    # 如果没有词典，使用纯HMM
    if not word_dict:
        return hmm_cut(text, model)

    result = []
    i = 0
    text_len = len(text)

    while i < text_len:
        # 尝试正向最大匹配
        max_match_len = 0
        for j in range(min(15, text_len - i), 0, -1):
            word = text[i:i + j]
            if word in word_dict:
                max_match_len = j
                break

        if max_match_len > 0:
            # 匹配到词典中的词
            result.append(text[i:i + max_match_len])
            i += max_match_len
        else:
            # 无法匹配（单字OOV），收集连续OOV片段
            oov_start = i
            i += 1

            # 继续收集后续的OOV单字
            while i < text_len:
                # 检查当前位置能否匹配词典（至少2字词）
                can_match = False
                for j in range(min(15, text_len - i), 1, -1):
                    if text[i:i + j] in word_dict:
                        can_match = True
                        break
                if can_match:
                    break
                i += 1

            # 对OOV片段使用HMM处理
            oov_text = text[oov_start:i]
            if len(oov_text) >= 2:
                hmm_result = hmm_cut(oov_text, model)
                result.extend(hmm_result)
            else:
                # 单字直接保留
                result.append(oov_text)

    return result


def cut(text, model, use_dict=True):
    """
    Segment Chinese text using the trained HMM model.

    Args:
        text: Chinese text to segment
        model: Trained HMM model
        use_dict: Whether to use dictionary (default True)

    Returns:
        List of segmented words
    """
    if use_dict and model.get('word_dict'):
        return cut_hmm_with_dict(text, model)
    else:
        return hmm_cut(text, model)


def load_stopwords(stopword_path):
    """Load stopwords from file"""
    with open(stopword_path, 'r', encoding='utf-8') as f:
        return set(line.strip() for line in f)


def segment_text(text, model, use_dict=True):
    """
    Segment Chinese text using either HMM or jieba based on USE_JIEBA setting.

    Args:
        text: Chinese text to segment
        model: Trained HMM model (used when USE_JIEBA is False)
        use_dict: Whether to use dictionary (default True)

    Returns:
        List of segmented words
    """
    if USE_JIEBA and JIEBA_AVAILABLE:
        return list(jieba.cut(text))
    else:
        return cut(text, model, use_dict=use_dict)


def segment_with_thulac(text, seg):
    """
    Segment Chinese text using thulac.

    Args:
        text: Chinese text to segment
        seg: thulac segmenter instance

    Returns:
        List of segmented words
    """
    result = seg.cut(text)
    return [word for word, _ in result]


def segment_sentence(segmenter_name, text, model=None, thulac_seg=None):
    """
    Segment text with specified segmenter.

    Args:
        segmenter_name: 'HMM', 'jieba', or 'thulac'
        text: Chinese text to segment
        model: Trained HMM model (for HMM segmenter)
        thulac_seg: thulac segmenter instance (for thulac)

    Returns:
        List of segmented words
    """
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
        if word:  # Skip empty words
            result.add((pos, pos + len(word), word))
            pos += len(word)
    return result


def calculate_prf(pred_words, gold_words):
    """
    Calculate Precision, Recall, and F1-score.

    Args:
        pred_words: List of predicted words
        gold_words: List of gold standard words

    Returns:
        Dictionary with precision, recall, f1, and detailed counts
    """
    # Create position-aware word sets
    pred_set = set()
    gold_set = set()

    # Build predicted word set with positions
    pos = 0
    for word in pred_words:
        if word:
            pred_set.add((pos, pos + len(word), word))
            pos += len(word)

    # Build gold word set with positions
    pos = 0
    for word in gold_words:
        if word:
            gold_set.add((pos, pos + len(word), word))
            pos += len(word)

    # Calculate correct predictions (intersection)
    correct = len(pred_set & gold_set)
    pred_total = len(pred_set)
    gold_total = len(gold_set)

    # Calculate metrics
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
    """
    Evaluate a segmenter against a reference (gold standard or thulac).

    Args:
        test_file: Path to test file
        segmenter_name: 'HMM', 'jieba', or 'thulac'
        model: Trained HMM model (for HMM segmenter)
        thulac_seg: thulac segmenter instance (for thulac)
        reference_gold: List of gold standard words (if available)

    Returns:
        Evaluation results dictionary
    """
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

            # Clean non-Chinese characters for HMM
            if segmenter_name in ['HMM', 'HMM+Dict']:
                clean_line = re.sub(r'[^\u4e00-\u9fa5]', '', line)
                if not clean_line:
                    continue
                use_dict = (segmenter_name == 'HMM+Dict')
                pred_words = cut(clean_line, model, use_dict=use_dict)
                # Use reference gold if available
                if reference_gold:
                    gold_words = [w for w in reference_gold[line_count] if w]
                else:
                    gold_words = segment_with_thulac(clean_line, thulac_seg) if thulac_seg else []
            elif segmenter_name == 'jieba':
                pred_words = list(jieba.cut(line))
                gold_words = reference_gold[line_count] if reference_gold else segment_with_thulac(line, thulac_seg)
            else:  # thulac
                pred_words = segment_with_thulac(line, thulac_seg)
                gold_words = pred_words  # Should not compare to itself

            # Calculate metrics for this line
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

    # Calculate overall metrics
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
        'error_lines': error_lines[:10]  # Keep first 10 error lines for display
    }


def run_evaluation(flight_news, model, eval_output_file=None):
    """
    Run evaluation comparing HMM (and optionally jieba) against thulac.

    Args:
        flight_news: Path to test file
        model: Trained HMM model
        eval_output_file: Path to save evaluation results (optional)
    """
    print("\n" + "=" * 70)
    print("Word Segmentation Evaluation")
    print("Reference segmenter: thulac")
    print("=" * 70)

    if not THULAC_AVAILABLE:
        print("ERROR: thulac is not available. Please install it first:")
        print("  pip install thulac")
        return

    # Initialize thulac
    print("\nInitializing thulac...")
    try:
        thulac_seg = thulac.thulac(seg_only=True)
        print("thulac initialized.")
    except Exception as e:
        print(f"Error initializing thulac: {e}")
        return

    # Get thulac results as reference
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

    # Results storage
    results_list = []
    use_jieba = USE_JIEBA and JIEBA_AVAILABLE

    # Evaluate HMM (without dictionary)
    print("\n" + "-" * 70)
    print("Evaluating HMM segmenter (pure HMM) against thulac...")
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

    # Evaluate HMM+Dict if dictionary is available
    if model.get('word_dict'):
        print("\n" + "-" * 70)
        print("Evaluating HMM+Dict segmenter against thulac...")
        hmm_dict_results = evaluate_segmenter(flight_news, 'HMM+Dict', model, thulac_seg, thulac_results)

        print(f"\n{'='*70}")
        print("HMM+Dict Evaluation Results (vs thulac as reference)")
        print(f"{'='*70}")
        print(f"  Precision: {hmm_dict_results['precision']*100:.2f}%")
        print(f"  Recall:    {hmm_dict_results['recall']*100:.2f}%")
        print(f"  F1 Score: {hmm_dict_results['f1']*100:.2f}%")
        print(f"\n  Correct words: {hmm_dict_results['correct']}")
        print(f"  HMM+Dict total: {hmm_dict_results['pred_total']}")
        print(f"  thulac total: {hmm_dict_results['gold_total']}")
        print(f"  Lines processed: {hmm_dict_results['line_count']}")
        results_list.append(('HMM+Dict', hmm_dict_results))
    else:
        print("\n[Skipping HMM+Dict evaluation - no dictionary in model]")

    # Evaluate jieba only if USE_JIEBA is True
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

    # Save evaluation results to file
    if eval_output_file:
        eval_dir = os.path.dirname(eval_output_file)
        if eval_dir:
            os.makedirs(eval_dir, exist_ok=True)
        eval_output = eval_output_file
    else:
        eval_dir = r'e:\NLP_wjm\1\results_eval'
        os.makedirs(eval_dir, exist_ok=True)
        eval_output = rf'{eval_dir}\hmm&jieba_to_thulac.txt'

    with open(eval_output, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Word Segmentation Evaluation Report\n")
        f.write("=" * 70 + "\n\n")

        f.write("Reference segmenter: thulac\n")
        f.write(f"Test file: {flight_news}\n")
        f.write(f"Lines processed: {hmm_results['line_count']}\n\n")

        for name, results in results_list:
            f.write("-" * 70 + "\n")
            f.write(f"{name} Evaluation Results (vs thulac as reference)\n")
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
    """
    Extract high-frequency words from text using segmentation.

    Args:
        text_path: Path to text file
        stopword_path: Path to stopword file
        model: Trained HMM model
        top_n: Number of top words to extract

    Returns:
        List of tuples (word, frequency)
    """
    # Load stopwords
    stopwords = load_stopwords(stopword_path)

    # Word frequency counter
    word_freq = defaultdict(int)

    segmenter_name = "jieba" if USE_JIEBA and JIEBA_AVAILABLE else "HMM"
    print(f"Processing text from {text_path}... (using {segmenter_name})")

    with open(text_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Segment the line
            words = segment_text(line, model)

            # Count words (excluding stopwords and single characters)
            for word in words:
                if word and len(word) > 1 and word not in stopwords:
                    word_freq[word] += 1

    # Sort by frequency
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)

    return sorted_words[:top_n]


def save_full_segmentation_results(text_path, output_path, model, stopword_path, use_dict=True):
    """
    Save full segmentation results with word frequencies to file.

    Args:
        text_path: Path to input text file
        output_path: Path to save segmentation results
        model: Trained HMM model
        stopword_path: Path to stopword file
        use_dict: Whether to use dictionary (default True)
    """
    # Load stopwords
    stopwords = load_stopwords(stopword_path)

    # Word frequency counter
    word_freq = defaultdict(int)

    segmenter_name = "jieba" if USE_JIEBA and JIEBA_AVAILABLE else ("HMM+Dict" if use_dict else "HMM")

    with open(text_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Segment the line
            words = segment_text(line, model, use_dict=use_dict)

            # Count words (excluding stopwords and single characters)
            for word in words:
                if word and len(word) > 1 and word not in stopwords:
                    word_freq[word] += 1

    # Sort by frequency
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)

    # Save to file
    with open(output_path, 'w', encoding='utf-8') as f_out:
        f_out.write(f"# 词频统计 (使用{segmenter_name})\n")
        f_out.write(f"# 输入文件: {text_path}\n")
        f_out.write("=" * 60 + "\n\n")

        for i, (word, freq) in enumerate(sorted_words, 1):
            f_out.write(f"{i:4}. {word}: {freq}\n")

        f_out.write("\n" + "=" * 60 + "\n")
        f_out.write(f"# 共统计到 {len(word_freq)} 个不同词汇\n")


def save_high_frequency_words(text_path, stopword_path, output_path, model, top_n=10, use_dict=True):
    """
    Extract and save high-frequency words from text.

    Args:
        text_path: Path to text file
        stopword_path: Path to stopword file
        output_path: Path to save high-frequency words
        model: Trained HMM model
        top_n: Number of top words to extract
        use_dict: Whether to use dictionary (default True)
    """
    # Load stopwords
    stopwords = load_stopwords(stopword_path)

    # Word frequency counter
    word_freq = defaultdict(int)

    segmenter_name = "jieba" if USE_JIEBA and JIEBA_AVAILABLE else ("HMM+Dict" if use_dict else "HMM")

    with open(text_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Segment the line
            words = segment_text(line, model, use_dict=use_dict)

            # Count words (excluding stopwords and single characters)
            for word in words:
                if word and len(word) > 1 and word not in stopwords:
                    word_freq[word] += 1

    # Sort by frequency
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    top_words = sorted_words[:top_n]

    # Save to file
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

    # Parse command line arguments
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
    parser.add_argument('--no-dict', action='store_true',
                       help='Disable dictionary matching (use pure HMM)')
    parser.add_argument('--dict', '-d',
                       help='External high-quality dictionary path')

    args = parser.parse_args()
    
    # Base directory
    base_dir = r'e:\NLP_wjm\1'
    os.makedirs(rf'{base_dir}\results', exist_ok=True)
    os.makedirs(rf'{base_dir}\results_top10', exist_ok=True)
    os.makedirs(rf'{base_dir}\results_eval', exist_ok=True)
    
    # Determine segmenter name and suffix
    use_jieba = args.jieba and JIEBA_AVAILABLE
    segmenter_name = "jieba" if use_jieba else "HMM"
    seg_suffix = "_jieba" if use_jieba else "_hmm"
    
    # Auto-generate model path from training corpus if not specified
    model_path = args.model
    train_corpus = args.train_corpus
    test_corpus = args.test_corpus
    
    if args.mode in ['all', 'train']:
        if not train_corpus:
            print("Error: --train-corpus is required in train/all mode")
            return
        # Auto-generate model name from training corpus
        if not model_path:
            corpus_name = os.path.splitext(os.path.basename(train_corpus))[0]
            model_path = rf'{base_dir}\icwb2-data\{corpus_name}_model.json'
    elif args.mode == 'eval':
        # Only auto-generate model path if not explicitly specified via -o
        if not model_path:
            if train_corpus:
                corpus_name = os.path.splitext(os.path.basename(train_corpus))[0]
                model_path = rf'{base_dir}\icwb2-data\{corpus_name}_model.json'
            else:
                model_path = rf'{base_dir}\hmm_model.json'
    
    # Use train_corpus for test if not specified
    if not test_corpus:
        test_corpus = train_corpus
    
    # Load or train model
    model = None
    if args.mode in ['all', 'train']:
        # Training mode
        print("=" * 60)
        print(f"{segmenter_name} Chinese Word Segmentation - Training Mode")
        print("=" * 60)
        
        print(f"\n[Training] Loading corpus from: {train_corpus}")
        model = train(train_corpus, model_path, external_dict_path=args.dict)
        print(f"[Training] Model saved to: {model_path}")
        print("[Training] Training completed!")
    
    if args.mode == 'train':
        print("\n[Training] Mode finished. Use '-m eval' to evaluate.")
        return

    # Load-only mode
    if args.mode == 'load':
        print("=" * 60)
        print("HMM Model Loading Mode")
        print("=" * 60)
        model = load_model(model_path)
        print("\n[Load] Model loaded. Use '-m eval' to evaluate with this model.")
        return

    # Evaluation mode (or all mode)
    print("\n" + "=" * 60)
    if args.mode == 'eval':
        print(f"{segmenter_name} Chinese Word Segmentation - Evaluation Mode")
    else:
        print(f"{segmenter_name} Chinese Word Segmentation - Full Mode")
    print("=" * 60)

    # Load model if not trained in this run
    if model is None:
        model = load_model(model_path)
    
    # Get names for output files
    model_name = os.path.splitext(os.path.basename(model_path))[0]  # e.g., "pku_training_model"
    test_name = os.path.splitext(os.path.basename(test_corpus))[0]  # e.g., "pku_test"

    # Determine whether to use dictionary
    use_dict = not args.no_dict
    if use_dict and not model.get('word_dict'):
        print("\n[Warning] Model has no dictionary. Using pure HMM mode.")
        use_dict = False

    # Update segmenter name based on mode
    if not use_jieba:
        segmenter_name = "HMM+Dict" if use_dict else "HMM"
        seg_suffix = "_hmm_dict" if use_dict else "_hmm"

    # Step 1: Save full segmentation results with word frequencies
    full_result_file = rf'{base_dir}\results\{seg_suffix}_{model_name}_{test_name}_full.txt'
    print(f"\n[Segmentation] Saving word frequency results...")
    save_full_segmentation_results(test_corpus, full_result_file, model, args.stopwords, use_dict=use_dict)
    print(f"[Segmentation] Results saved to: {full_result_file}")

    # Step 2: Extract and save high-frequency words
    fast_result_file = rf'{base_dir}\results_top10\{seg_suffix}_{model_name}_{test_name}_top10.txt'
    print(f"\n[High-Frequency] Extracting top words...")
    save_high_frequency_words(test_corpus, args.stopwords, fast_result_file, model, 10, use_dict=use_dict)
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
            words = segment_text(line, model, use_dict=use_dict)
            for word in words:
                if word and len(word) > 1 and word not in stopwords:
                    word_freq[word] += 1

    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:10]
    for i, (word, freq) in enumerate(sorted_words, 1):
        print(f"{i:2}. {word}: {freq}")

    # Step 4: Run evaluation (if not skipped)
    if not args.no_eval and THULAC_AVAILABLE:
        print("\n" + "=" * 60)
        print("[Evaluation] Starting evaluation against thulac...")
        
        eval_output = rf'{base_dir}\results_eval\{seg_suffix}_{model_name}_to_{test_name}.txt'
        run_evaluation(test_corpus, model, eval_output)


if __name__ == "__main__":
    main()
