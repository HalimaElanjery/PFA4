"""
Préparation des données pour BERT - Train/Test Split et Tokenization
"""

import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
from torch.utils.data import Dataset
import os

# Chemins
DATA_PATH = "data/processed/clean_dataset.csv"
OUTPUT_DIR = "data/processed"

# Configuration
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128
TEST_SIZE = 0.2
RANDOM_STATE = 42

class SentimentDataset(Dataset):
    """Dataset PyTorch pour l'analyse de sentiments."""
    
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def load_and_split_data():
    """Charger les données et les diviser en train/test."""
    print("📂 Chargement des données...")
    
    df = pd.read_csv(DATA_PATH)
    print(f"  Total: {len(df)} lignes")
    
    # Mapper les labels de [-1, 0, 1] à [0, 1, 2] pour BERT
    label_mapping = {-1: 0, 0: 1, 1: 2}
    df['label'] = df['category'].map(label_mapping)
    
    # Diviser les données
    print("\n🔀 Train/Test Split...")
    train_df, test_df = train_test_split(
        df, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE,
        stratify=df['label']
    )
    
    print(f"  Train: {len(train_df)} lignes")
    print(f"  Test: {len(test_df)} lignes")
    
    return train_df, test_df

def create_tokenizer():
    """Créer le tokenizer BERT."""
    print(f"\n🔧 Chargement du tokenizer: {MODEL_NAME}")
    
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    
    return tokenizer

def create_datasets(train_df, test_df, tokenizer):
    """Créer les datasets PyTorch."""
    print("\n📦 Création des datasets...")
    
    train_dataset = SentimentDataset(
        texts=train_df['text'].values,
        labels=train_df['label'].values,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH
    )
    
    test_dataset = SentimentDataset(
        texts=test_df['text'].values,
        labels=test_df['label'].values,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH
    )
    
    print(f"  Train dataset: {len(train_dataset)} samples")
    print(f"  Test dataset: {len(test_dataset)} samples")
    
    return train_dataset, test_dataset

def save_splits(train_df, test_df):
    """Sauvegarder les splits train/test."""
    print("\n💾 Sauvegarde des splits...")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    train_df.to_csv(f"{OUTPUT_DIR}/train_split.csv", index=False)
    test_df.to_csv(f"{OUTPUT_DIR}/test_split.csv", index=False)
    
    print(f"  Train: {OUTPUT_DIR}/train_split.csv")
    print(f"  Test: {OUTPUT_DIR}/test_split.csv")

def compute_metrics(eval_pred):
    """Métriques pour l'évaluation."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    precision = precision_score(labels, predictions, average='weighted')
    recall = recall_score(labels, predictions, average='weighted')
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    """Fonction principale."""
    print("=" * 60)
    print("  PRÉPARATION DES DONNÉES POUR BERT")
    print("=" * 60)
    
    # Charger et diviser les données
    train_df, test_df = load_and_split_data()
    
    # Créer le tokenizer
    tokenizer = create_tokenizer()
    
    # Créer les datasets
    train_dataset, test_dataset = create_datasets(train_df, test_df, tokenizer)
    
    # Sauvegarder les splits
    save_splits(train_df, test_df)
    
    print("\n" + "=" * 60)
    print("  ✅ PRÉPARATION TERMINÉE!")
    print("=" * 60)
    
    return train_dataset, test_dataset, tokenizer

if __name__ == "__main__":
    train_dataset, test_dataset, tokenizer = main()