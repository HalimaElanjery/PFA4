"""
Nettoyage et préparation des données Twitter et Reddit pour l'analyse des sentiments.
"""

import pandas as pd
import numpy as np
import os

from merge_data import load_raw_data, merge_raw_data
from clean_text import clean_text

# Chemins des fichiers
OUTPUT_DIR = os.path.join("..", "data", "processed")


def load_data():
    """Charger les données Twitter et Reddit."""
    print("📂 Chargement des données...")

    twitter_df, reddit_df = load_raw_data()
    print(f"  Twitter: {len(twitter_df)} lignes")
    print(f"  Reddit: {len(reddit_df)} lignes")

    return twitter_df, reddit_df

def prepare_dataset(twitter_df, reddit_df):
    """Préparer et fusionner les datasets."""
    print("\n🔧 Préparation des données...")

    combined_df = merge_raw_data(twitter_df, reddit_df)
    print(f"  Dataset combiné: {len(combined_df)} lignes")

    return combined_df

def clean_dataset(df):
    """Nettoyer le dataset combiné."""
    print("\n🧹 Nettoyage du dataset...")
    
    # Supprimer les lignes avec des valeurs manquantes
    initial_count = len(df)
    df = df.dropna(subset=['text', 'category'])
    print(f"  Valeurs manquantes supprimées: {initial_count - len(df)}")
    
    # Convertir les catégories en entiers
    df['category'] = df['category'].astype(int)
    
    # Filtrer les catégories valides (-1, 0, 1)
    df = df[df['category'].isin([-1, 0, 1])]
    print(f"  Catégories valides: {len(df)} lignes")
    
    # Nettoyer les textes
    df['text'] = df['text'].apply(clean_text)
    
    # Supprimer les textes vides
    df = df[df['text'].str.len() > 0]
    print(f"  Textes non vides: {len(df)} lignes")
    
    return df

def analyze_dataset(df):
    """Analyser le dataset nettoyé."""
    print("\n📊 Analyse du dataset...")
    
    # Distribution des catégories
    print("\n  Distribution des sentiments:")
    sentiment_counts = df['category'].value_counts().sort_index()
    for cat, count in sentiment_counts.items():
        label = {-1: "Négatif", 0: "Neutre", 1: "Positif"}.get(cat, "Inconnu")
        print(f"    {cat} ({label}): {count} ({count/len(df)*100:.1f}%)")
    
    # Distribution par source
    print("\n  Distribution par source:")
    source_counts = df['source'].value_counts()
    for source, count in source_counts.items():
        print(f"    {source}: {count}")
    
    # Longueur moyenne des textes
    df['text_length'] = df['text'].str.split().str.len()
    print(f"\n  Longueur moyenne des textes: {df['text_length'].mean():.1f} mots")
    
    return df

def save_dataset(df):
    """Sauvegarder le dataset nettoyé."""
    print("\n💾 Sauvegarde du dataset...")
    
    # Créer le répertoire de sortie si nécessaire
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Sauvegarder le dataset complet
    output_path = f"{OUTPUT_DIR}/clean_dataset.csv"
    df.to_csv(output_path, index=False)
    print(f"  Dataset sauvegardé: {output_path}")
    
    # Sauvegarder les datasets séparés par source
    for source in df['source'].unique():
        source_df = df[df['source'] == source]
        source_path = f"{OUTPUT_DIR}/{source}_clean.csv"
        source_df.to_csv(source_path, index=False)
        print(f"  {source} dataset sauvegardé: {source_path}")
    
    return output_path

def main():
    """Fonction principale."""
    print("=" * 60)
    print("  NETTOYAGE DES DONNÉES - SENTIMENT ANALYSIS")
    print("=" * 60)
    
    # Charger les données
    twitter_df, reddit_df = load_data()
    
    # Préparer le dataset
    combined_df = prepare_dataset(twitter_df, reddit_df)
    
    # Nettoyer le dataset
    clean_df = clean_dataset(combined_df)
    
    # Analyser le dataset
    clean_df = analyze_dataset(clean_df)
    
    # Sauvegarder le dataset
    output_path = save_dataset(clean_df)
    
    print("\n" + "=" * 60)
    print("  ✅ NETTOYAGE TERMINÉ!")
    print("=" * 60)
    
    return clean_df

if __name__ == "__main__":
    df = main()