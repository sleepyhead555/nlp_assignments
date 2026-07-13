"""
BiLSTM + CRF 中文分词训练脚本
"""

import os
import random
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from lstm_crf import BiLSTM_CRF, CharTokenizer, TAG_TO_IDX, char_to_bmes, bmes_to_words, IDX_TO_TAG


def load_training_data(file_path, encoding='gbk'):
    """加载已分词的训练语料"""
    sentences = []
    with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line:
                sentences.append(line)
    return sentences


class SegmentationDataset(Dataset):
    def __init__(self, sentences, tokenizer, max_length=128):
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        words = sentence.split()
        chars = []
        for word in words:
            chars.extend(list(word))

        char_indices = self.tokenizer.encode(chars, max_length=self.max_length)

        tags = []
        for word in words:
            tags.extend(char_to_bmes(word))

        # 转换为整数索引
        tags = [TAG_TO_IDX[t] for t in tags]

        if len(tags) < self.max_length:
            tags += [TAG_TO_IDX['S']] * (self.max_length - len(tags))
        else:
            tags = tags[:self.max_length]

        return {
            'chars': torch.tensor(char_indices, dtype=torch.long),
            'tags': torch.tensor(tags, dtype=torch.long)
        }


def collate_fn(batch):
    chars = torch.stack([item['chars'] for item in batch])
    tags = torch.stack([item['tags'] for item in batch])
    mask = (chars != 0)
    return chars, tags, mask


def segment_sentence(model, tokenizer, sentence, max_length=128):
    """对单个句子进行分词"""
    model.eval()
    chars = list(sentence)
    char_indices = tokenizer.encode(chars, max_length=max_length)
    char_tensor = torch.tensor([char_indices], dtype=torch.long)

    with torch.no_grad():
        tag_indices = model.decode(char_tensor)[0]

    tag_indices = tag_indices[:len(chars)]
    tags = [IDX_TO_TAG[idx] for idx in tag_indices]
    words = bmes_to_words(chars, tags)

    return words


def main():
    # Paths
    DATA_DIR = r'e:\NLP_wjm\1'
    TRAIN_FILE = os.path.join(DATA_DIR, r'E:\NLP_wjm\1\icwb2-data\training\msr_training.txt')
    MODEL_DIR = r'e:\NLP_wjm\1\model'
    VOCAB_FILE = os.path.join(MODEL_DIR, r'lstm_crf_v4.json')
    MODEL_FILE = os.path.join(MODEL_DIR, r'lstm_crf_v4.pt')

    # Parameters
    EMBEDDING_DIM = 128
    HIDDEN_DIM = 256
    NUM_LAYERS = 1
    DROPOUT = 0.2
    MAX_LENGTH = 128
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 20

    device = torch.device('cpu')
    print(f'Using device: {device}')

    # Create model directory
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load data
    print('Loading training data...')
    sentences = load_training_data(TRAIN_FILE, encoding='gbk')
    print(f'Loaded {len(sentences)} sentences')

    # Build vocabulary
    print('Building vocabulary...')
    tokenizer = CharTokenizer()
    tokenizer.build_vocab(sentences)
    print(f'Vocabulary size: {tokenizer.vocab_size}')
    tokenizer.save(VOCAB_FILE)

    # Split data
    random.seed(42)
    random.shuffle(sentences)
    split_idx = int(len(sentences) * 0.9)
    train_sentences = sentences[:split_idx]
    val_sentences = sentences[split_idx:]
    print(f'Train: {len(train_sentences)}, Val: {len(val_sentences)}')

    # Create dataloaders
    train_dataset = SegmentationDataset(train_sentences, tokenizer, max_length=MAX_LENGTH)
    val_dataset = SegmentationDataset(val_sentences, tokenizer, max_length=MAX_LENGTH)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # Create model
    print('Creating model...')
    model = BiLSTM_CRF(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    )
    model = model.to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Model parameters: {num_params:,}')

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # Training
    best_val_loss = float('inf')

    print('\n' + '='*50)
    print('Starting training...')
    print('='*50)

    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch + 1}/{NUM_EPOCHS}')

        # Train
        model.train()
        total_loss = 0
        num_batches = 0

        pbar = tqdm(train_loader, desc='Training')
        for chars, tags, mask in pbar:
            chars = chars.to(device)
            tags = tags.to(device)
            mask = mask.to(device)

            optimizer.zero_grad()
            loss = model.loss(chars, tags, mask=mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        train_loss = total_loss / num_batches
        print(f'Train Loss: {train_loss:.4f}')

        # Validate
        model.eval()
        val_loss = 0
        val_batches = 0
        with torch.no_grad():
            for chars, tags, mask in val_loader:
                chars = chars.to(device)
                tags = tags.to(device)
                mask = mask.to(device)
                loss = model.loss(chars, tags, mask=mask)
                val_loss += loss.item()
                val_batches += 1

        val_loss /= val_batches
        print(f'Val Loss: {val_loss:.4f}')

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, MODEL_FILE)
            print(f'Model saved (val_loss: {val_loss:.4f})')

    print('\n' + '='*50)
    print(f'Training completed! Best val_loss: {best_val_loss:.4f}')
    print('='*50)

    # Test
    print('\nTesting segmentation...')
    test_sentences = [
        '深圳航空ZH9247航班在四川攀枝花机场降落时发生跑道外接地不安全事件',
        '民航西南管理局通过媒体公布了初步调查报告',
        '飞机机腹出现两处大小为20*12*3.2厘米的损伤',
    ]

    for sentence in test_sentences:
        words = segment_sentence(model, tokenizer, sentence, MAX_LENGTH)
        print(f'\n原文: {sentence}')
        print(f'分词: {" | ".join(words)}')

    print(f'\nModel saved to: {MODEL_FILE}')


if __name__ == '__main__':
    main()
