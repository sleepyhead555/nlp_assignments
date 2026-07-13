"""
BERT-CRF-based Chinese Word Segmentation

This script implements:
1. BERT + CRF for Chinese word segmentation using BMES tagging
2. Training with labeled corpus
3. Inference using Viterbi decoding for CRF
4. Evaluation against thulac as reference
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
import re
import json
import os
import sys
from collections import defaultdict
from tqdm import tqdm

# Try to import thulac
try:
    import thulac
    THULAC_AVAILABLE = True
    print("thulac is available - will be used as reference for evaluation.")
except ImportError:
    THULAC_AVAILABLE = False
    print("Warning: thulac is not installed. Run: pip install thulac")

# Force UTF-8 encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Label definitions
label2id = {'[PAD]': 0, 'B': 1, 'M': 2, 'E': 3, 'S': 4}
id2label = {v: k for k, v in label2id.items()}


def get_tags(word):
    """Generate BMES tags for a word"""
    if len(word) == 1:
        return ['S']
    else:
        return ['B'] + ['M'] * (len(word) - 2) + ['E']


def prepare_data(corpus_path, tokenizer, max_length=256):
    """
    Prepare training data from corpus.
    
    Args:
        corpus_path: Path to training corpus (space-separated words)
        tokenizer: BERT tokenizer
        max_length: Maximum sequence length
    
    Returns:
        List of (input_ids, attention_mask, labels)
    """
    data = []
    
    encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030', 'iso-8859-1']
    for encoding in encodings:
        try:
            with open(corpus_path, 'r', encoding=encoding) as f:
                for line in tqdm(f, desc="Preparing data"):
                    line = line.strip()
                    if not line:
                        continue
                    
                    # Split by whitespace to get words
                    words = line.split()
                    
                    # Convert to characters and labels
                    chars = []
                    labels = []
                    for word in words:
                        if not word:
                            continue
                        word_tags = get_tags(word)
                        for char, tag in zip(word, word_tags):
                            chars.append(char)
                            labels.append(tag)
                    
                    if not chars:
                        continue
                    
                    # Tokenize using BERT tokenizer
                    # Note: BERT tokenizer may split Chinese chars further
                    # For simplicity, we use char-level approach
                    text = ''.join(chars)

                    # Encode text character by character for accurate label alignment
                    # This avoids subword tokenization issues
                    bert_tokens = []
                    char_to_labels = []  # Map each BERT token to its original label

                    for char, label in zip(chars, labels):
                        token = tokenizer.tokenize(char)
                        bert_tokens.extend(token)
                        # All subword pieces get the same label as the original char
                        char_to_labels.extend([label] * len(token))

                    # Convert tokens to IDs
                    input_ids = tokenizer.convert_tokens_to_ids(bert_tokens)

                    # Add special tokens
                    input_ids = [tokenizer.cls_token_id] + input_ids + [tokenizer.sep_token_id]

                    # Truncate if necessary
                    if len(input_ids) > max_length - 2:  # Account for [CLS] and [SEP]
                        input_ids = input_ids[:max_length - 2]

                    # Pad to max_length
                    while len(input_ids) < max_length:
                        input_ids.append(tokenizer.pad_token_id)

                    # Convert to tensors (2D: will be batched by DataLoader)
                    input_ids = torch.tensor(input_ids, dtype=torch.long)
                    attention_mask = (torch.tensor(input_ids, dtype=torch.long) != tokenizer.pad_token_id).long()

                    # Create labels with special tokens
                    label_ids = [label2id['S']]  # [CLS] token
                    label_ids.extend([label2id.get(l, label2id['S']) for l in char_to_labels])
                    label_ids.append(label2id['S'])  # [SEP] token

                    # Truncate labels to match input_ids length
                    if len(label_ids) > max_length:
                        label_ids = label_ids[:max_length]

                    # Pad labels
                    while len(label_ids) < max_length:
                        label_ids.append(label2id['[PAD]'])

                    label_ids = torch.tensor(label_ids, dtype=torch.long)
                    
                    data.append({
                        'input_ids': input_ids,
                        'attention_mask': attention_mask,
                        'labels': label_ids
                    })
            
            break  # Successfully read file
        except UnicodeDecodeError:
            continue
    
    return data


class BertCRFModel(nn.Module):
    """
    BERT + CRF for sequence labeling.
    """
    def __init__(self, bert_model_name='bert-base-chinese', num_labels=5, dropout=0.1):
        super(BertCRFModel, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        self.num_labels = num_labels
        
        # CRF layer
        self.crf = CRF(num_labels)
    
    def forward(self, input_ids, attention_mask, labels=None):
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            labels: Gold labels (optional, for loss computation)
        
        Returns:
            logits or (loss, decoded_tags)
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)
        
        if labels is not None:
            # Compute CRF loss
            loss = self.crf(logits, labels, mask=attention_mask.bool())
            return loss, logits
        else:
            # Decode using Viterbi
            decoded = self.crf.decode(logits, mask=attention_mask.bool())
            return logits, decoded


class CRF(nn.Module):
    """
    Conditional Random Field layer.
    """
    def __init__(self, num_tags):
        super(CRF, self).__init__()
        self.num_tags = num_tags
        
        # Transition matrix: transitions[i][j] = score of transitioning from j to i
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))
        
        self._init_transitions()
    
    def _init_transitions(self):
        """Initialize transitions"""
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
    
    def forward(self, emissions, tags, mask=None):
        """
        Compute negative log likelihood.
        
        Args:
            emissions: (batch_size, seq_len, num_tags)
            tags: (batch_size, seq_len)
            mask: (batch_size, seq_len)
        
        Returns:
            negative log likelihood
        """
        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.bool)
        
        # Compute log likelihood
        numerator = self._compute_score(emissions, tags, mask)
        denominator = self._compute_normalizer(emissions, mask)
        llh = numerator - denominator
        return -llh.mean()
    
    def decode(self, emissions, mask=None):
        """
        Decode the best tag sequence using Viterbi.
        
        Args:
            emissions: (batch_size, seq_len, num_tags)
            mask: (batch_size, seq_len)
        
        Returns:
            best tag sequences
        """
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)
        
        batch_size, seq_len = emissions.shape[:2]
        
        # Initialize
        score = self.start_transitions + emissions[:, 0]
        history = []
        
        for i in range(1, seq_len):
            # Broadcast score
            broadcast_score = score.unsqueeze(2)
            broadcast_emissions = emissions[:, i].unsqueeze(1)
            
            # Compute next score
            next_score = broadcast_score + self.transitions + broadcast_emissions
            next_score, indices = next_score.max(dim=1)
            
            score = next_score * mask[:, i].unsqueeze(1) + score * (~mask[:, i]).unsqueeze(1)
            history.append(indices * mask[:, i].long().unsqueeze(1))
        
        # Add end transition
        score += self.end_transitions
        
        # Backtrack
        seq_ends = mask.long().sum(dim=1) - 1
        best_tags_list = []
        
        for idx in range(batch_size):
            _, best_last_tag = score[idx].max(dim=0)
            best_tags = [best_last_tag.item()]
            
            for hist in reversed(history[:seq_ends[idx]]):
                best_last_tag = hist[idx][best_last_tag]
                best_tags.append(best_last_tag.item())
            
            best_tags.reverse()
            best_tags_list.append(best_tags)
        
        return best_tags_list
    
    def _compute_score(self, emissions, tags, mask):
        """Compute the score of a given tag sequence"""
        seq_len = emissions.shape[1]
        
        # Start score
        score = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)
        
        for i in range(1, seq_len):
            transition_score = self.transitions[tags[:, i], tags[:, i-1]]
            emission_score = emissions[:, i].gather(1, tags[:, i].unsqueeze(1)).squeeze(1)
            score += (transition_score + emission_score) * mask[:, i]
        
        # End score
        seq_ends = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, seq_ends.unsqueeze(1)).squeeze(1)
        score += self.end_transitions[last_tags]
        
        return score
    
    def _compute_normalizer(self, emissions, mask):
        """Compute the log-sum-exp of all possible tag sequences"""
        seq_len = emissions.shape[1]
        
        score = self.start_transitions + emissions[:, 0]
        
        for i in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)
            broadcast_emissions = emissions[:, i].unsqueeze(1)
            
            next_score = broadcast_score + self.transitions + broadcast_emissions
            next_score = torch.logsumexp(next_score, dim=1)
            
            score = next_score * mask[:, i].unsqueeze(1) + score * (~mask[:, i]).unsqueeze(1)
        
        score += self.end_transitions
        return torch.logsumexp(score, dim=1)


class SegmentationDataset(Dataset):
    """Dataset for word segmentation"""
    
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


def train(model, train_loader, optimizer, scheduler, num_epochs, model_save_path):
    """Train the model"""
    model.train()
    
    for epoch in range(num_epochs):
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            loss, _ = model(input_ids, attention_mask, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")
        
        # Save model after each epoch
        torch.save(model.state_dict(), model_save_path)
        print(f"Model saved to {model_save_path}")


def segment_text(model, tokenizer, text, device):
    """
    Segment Chinese text using trained model.

    Args:
        model: Trained BERT-CRF model
        tokenizer: BERT tokenizer
        text: Chinese text to segment
        device: torch device

    Returns:
        List of segmented words
    """
    model.eval()

    # Clean text: keep only Chinese characters
    text = re.sub(r'[^\u4e00-\u9fa5]', '', text)

    if not text:
        return []

    # Tokenize character by character (consistent with training)
    bert_tokens = []
    for char in text:
        token = tokenizer.tokenize(char)
        bert_tokens.extend(token)

    # Add special tokens
    tokens_with_special = [tokenizer.cls_token] + bert_tokens + [tokenizer.sep_token]

    # Convert to IDs
    input_ids_list = tokenizer.convert_tokens_to_ids(tokens_with_special)

    max_length = 256
    # Truncate if necessary
    if len(input_ids_list) > max_length:
        input_ids_list = input_ids_list[:max_length]

    # Pad to max_length
    while len(input_ids_list) < max_length:
        input_ids_list.append(tokenizer.pad_token_id)

    input_ids = torch.tensor(input_ids_list, dtype=torch.long).unsqueeze(0).to(device)
    attention_mask = (input_ids != tokenizer.pad_token_id).long().to(device)

    # Predict
    with torch.no_grad():
        _, decoded = model(input_ids, attention_mask)

    # Convert to labels
    predicted_labels = decoded[0]

    # Collect characters and their labels (skip special tokens)
    chars = []
    labels = []
    seq_len = len(tokens_with_special)

    idx = 1  # Skip [CLS]
    while idx < len(predicted_labels) and idx < seq_len:
        label_id = predicted_labels[idx]
        if idx < len(input_ids_list):
            token = tokens_with_special[idx]

            if token == tokenizer.sep_token:
                break
            elif token != tokenizer.pad_token:
                chars.append(token)
                labels.append(id2label[label_id] if isinstance(label_id, int) else id2label[label_id.item()])
        idx += 1

    # Segment based on labels
    words = []
    current_word = []

    for char, label in zip(chars, labels):
        current_word.append(char)

        if label == 'E' or label == 'S':
            words.append(''.join(current_word))
            current_word = []

    # Handle remaining characters
    if current_word:
        words.append(''.join(current_word))

    return words


def load_stopwords(stopword_path):
    """Load stopwords from file"""
    with open(stopword_path, 'r', encoding='utf-8') as f:
        return set(line.strip() for line in f)


def segment_with_thulac(text, seg):
    """Segment Chinese text using thulac."""
    result = seg.cut(text)
    return [word for word, _ in result]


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


def evaluate_against_thulac(model, tokenizer, device, test_file, thulac_seg):
    """
    Evaluate BERT-CRF segmentation against thulac as reference.
    
    Args:
        model: Trained BERT-CRF model
        tokenizer: BERT tokenizer
        device: torch device
        test_file: Path to test corpus
        thulac_seg: Initialized thulac segmenter
    
    Returns:
        Dictionary containing evaluation metrics
    """
    print("\n" + "-" * 70)
    print("Evaluating BERT-CRF against thulac...")
    
    total_correct = 0
    total_pred = 0
    total_gold = 0
    line_count = 0
    
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Evaluating"):
            line = line.strip()
            if not line:
                continue
            
            # Get BERT-CRF prediction
            pred_words = segment_text(model, tokenizer, line, device)
            
            # Get thulac result as reference
            gold_words = segment_with_thulac(line, thulac_seg)
            
            # Calculate metrics
            result = calculate_prf(pred_words, gold_words)
            
            total_correct += result['correct']
            total_pred += result['pred_total']
            total_gold += result['gold_total']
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
        'line_count': line_count
    }


def run_evaluation(model, tokenizer, device, flight_news, eval_output_file):
    """
    Run evaluation comparing BERT-CRF against thulac.
    
    Args:
        model: Trained BERT-CRF model
        tokenizer: BERT tokenizer
        device: torch device
        flight_news: Test corpus path
        eval_output_file: Output file path for evaluation results
    """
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

    # Evaluate BERT-CRF
    results = evaluate_against_thulac(model, tokenizer, device, flight_news, thulac_seg)

    # Print results
    print(f"\n{'='*70}")
    print("BERT-CRF Evaluation Results (vs thulac as reference)")
    print(f"{'='*70}")
    print(f"  Precision: {results['precision']*100:.2f}%")
    print(f"  Recall:    {results['recall']*100:.2f}%")
    print(f"  F1 Score: {results['f1']*100:.2f}%")
    print(f"\n  Correct words: {results['correct']}")
    print(f"  BERT-CRF total: {results['pred_total']}")
    print(f"  thulac total: {results['gold_total']}")
    print(f"  Lines processed: {results['line_count']}")

    # Save evaluation results
    eval_dir = os.path.dirname(eval_output_file)
    if eval_dir:
        os.makedirs(eval_dir, exist_ok=True)

    with open(eval_output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Word Segmentation Evaluation Report\n")
        f.write("=" * 70 + "\n\n")
        f.write("Model: BERT-CRF\n")
        f.write("Reference segmenter: thulac\n")
        f.write(f"Test file: {flight_news}\n")
        f.write(f"Lines processed: {results['line_count']}\n\n")

        f.write("-" * 70 + "\n")
        f.write("BERT-CRF Evaluation Results\n")
        f.write("-" * 70 + "\n")
        f.write(f"  Precision: {results['precision']*100:.2f}%\n")
        f.write(f"  Recall:    {results['recall']*100:.2f}%\n")
        f.write(f"  F1 Score:  {results['f1']*100:.2f}%\n\n")
        f.write(f"  Correct words: {results['correct']}\n")
        f.write(f"  BERT-CRF total: {results['pred_total']}\n")
        f.write(f"  thulac total: {results['gold_total']}\n")

    print(f"\nEvaluation results saved to: {eval_output_file}")


def extract_high_frequency_words(text_path, stopword_path, model, tokenizer, device, top_n=10):
    """Extract high-frequency words from segmented text"""
    stopwords = load_stopwords(stopword_path)
    word_freq = defaultdict(int)
    
    with open(text_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            words = segment_text(model, tokenizer, line, device)
            
            for word in words:
                if word and len(word) > 1 and word not in stopwords:
                    word_freq[word] += 1
    
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    return sorted_words[:top_n]


def save_full_segmentation_results(text_path, output_path, model, tokenizer, device):
    """Save full segmentation results"""
    with open(text_path, 'r', encoding='utf-8') as f_in, \
         open(output_path, 'w', encoding='utf-8') as f_out:
        
        f_out.write("# 完整分词结果 (使用BERT-CRF)\n")
        f_out.write(f"# 输入文件: {text_path}\n")
        f_out.write("=" * 60 + "\n\n")
        
        line_num = 0
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            
            line_num += 1
            words = segment_text(model, tokenizer, line, device)
            
            f_out.write(f"[原文 {line_num}] {line}\n")
            f_out.write(f"[分词 {line_num}] {' | '.join(words)}\n\n")
        
        f_out.write("=" * 60 + "\n")
        f_out.write(f"# 共处理 {line_num} 行文本\n")


def main():
    """Main function"""
    
    # File paths
    train_corpus = r'e:\NLP_wjm\1\实训专题1\trainCorpus.txt'
    flight_news = r'e:\NLP_wjm\1\实训专题1\flightnews.txt'
    stopwords_file = r'e:\NLP_wjm\1\实训专题1\stopword.txt'
    model_save_path = r'e:\NLP_wjm\1\model\bert_crf_model.pth'
    
    # Output paths
    results_dir = r'e:\NLP_wjm\1\results'
    results_fast_dir = r'e:\NLP_wjm\1\results_fast'
    results_eval_dir = r'e:\NLP_wjm\1\results_eval'
    
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(results_fast_dir, exist_ok=True)
    os.makedirs(results_eval_dir, exist_ok=True)
    
    # Hyperparameters
    BERT_MODEL_NAME = 'bert-base-chinese'
    MAX_LENGTH = 256
    BATCH_SIZE = 4          # 减小batch size，小数据集用小batch更稳定
    NUM_EPOCHS = 12         # 增加epoch数量，BERT需要更多训练
    LEARNING_RATE = 1e-5    # 使用更小的学习率
    
    print("=" * 60)
    print("BERT-CRF Chinese Word Segmentation")
    print("=" * 60)
    
    # Load tokenizer
    print("\n[Step 1] Loading BERT tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
    print("Tokenizer loaded!")
    
    # Check if model exists
    if os.path.exists(model_save_path):
        print(f"\n[Step 2] Loading existing model from {model_save_path}...")
        model = BertCRFModel(BERT_MODEL_NAME, num_labels=len(label2id))
        model.load_state_dict(torch.load(model_save_path, map_location=device))
        model.to(device)
        print("Model loaded!")
    else:
        # Prepare data
        print("\n[Step 2] Preparing training data...")
        train_data = prepare_data(train_corpus, tokenizer, MAX_LENGTH)
        print(f"Prepared {len(train_data)} samples")
        
        if len(train_data) == 0:
            print("Error: No training data loaded. Please check the corpus file.")
            return
        
        # Create dataset and dataloader
        train_dataset = SegmentationDataset(train_data)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        # Initialize model
        print("\n[Step 3] Initializing BERT-CRF model...")
        model = BertCRFModel(BERT_MODEL_NAME, num_labels=len(label2id))
        model.to(device)
        print("Model initialized!")
        
        # Optimizer and scheduler
        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
        total_steps = len(train_loader) * NUM_EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * 0.1),
            num_training_steps=total_steps
        )
        
        # Train
        print("\n[Step 4] Training model...")
        train(model, train_loader, optimizer, scheduler, NUM_EPOCHS, model_save_path)
    
    # Save full segmentation results
    print("\n[Step 5] Saving full segmentation results...")
    full_result_file = os.path.join(results_dir, '_bertcrf_full.txt')
    save_full_segmentation_results(flight_news, full_result_file, model, tokenizer, device)
    print(f"Full segmentation results saved to: {full_result_file}")
    
    # Extract high-frequency words
    print("\n[Step 6] Extracting high-frequency words...")
    top_words = extract_high_frequency_words(flight_news, stopwords_file, model, tokenizer, device, 10)
    
    print("\nTop 10 High-Frequency Words (using BERT-CRF):")
    print("-" * 30)
    for i, (word, freq) in enumerate(top_words, 1):
        print(f"{i:2}. {word}: {freq}")
    
    # Save high-frequency words
    fast_result_file = os.path.join(results_fast_dir, '_bertcrf_top10.txt')
    with open(fast_result_file, 'w', encoding='utf-8') as f:
        f.write("# 高频词统计 (使用BERT-CRF)\n")
        f.write(f"# 输入文件: {flight_news}\n")
        f.write(f"# 统计词数: 前10位\n")
        f.write("=" * 60 + "\n\n")
        
        for i, (word, freq) in enumerate(top_words, 1):
            f.write(f"{i:2}. {word}: {freq}\n")
    
    print(f"\nHigh-frequency words saved to: {fast_result_file}")
    
    # Run evaluation against thulac
    eval_output_file = os.path.join(results_eval_dir, '_bertcrf_to_thulac.txt')
    if THULAC_AVAILABLE:
        run_evaluation(model, tokenizer, device, flight_news, eval_output_file)
    else:
        print("\n[Skipping evaluation - thulac is not installed]")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
