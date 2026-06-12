"""
Validation et analyse du dataset nettoyé.
"""

import pandas as pd
import os

DATA_PATH = os.path.join("..", "data", "processed", "clean_dataset.csv")


def load_dataset():
    """Charger le dataset nettoyé."""
    print("📂 Chargement du dataset...")
    df = pd.read_csv(DATA_PATH)
    return df


def validate_dataset(df):
    """Valider la qualité du dataset."""
    print("\n" + "=" * 60)
    print("  VALIDATION DU DATASET")
    print("=" * 60)

    # 1. Taille générale
    print(f"\n📊 Taille du dataset:")
    print(f"  Total: {len(df):,} lignes")
    print(f"  Colonnes: {len(df.columns)}")
    print(f"  Colonnes: {list(df.columns)}")

    # 2. Valeurs manquantes
    print(f"\n❌ Valeurs manquantes:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print(f"  Aucune valeur manquante ✅")
    else:
        print(missing[missing > 0])

    # 3. Types de données
    print(f"\n🔍 Types de données:")
    print(df.dtypes)

    # 4. Distribution des sentiments
    print(f"\n📈 Distribution des sentiments:")
    sentiment_map = {-1: "Négatif", 0: "Neutre", 1: "Positif"}
    dist = df['category'].value_counts().sort_index()
    for cat, count in dist.items():
        label = sentiment_map.get(cat, "Inconnu")
        pct = count / len(df) * 100
        bar = "█" * int(pct / 2)
        print(f"  {label:8} ({cat:2}): {count:7,} ({pct:5.1f}%) {bar}")

    # 5. Distribution par source
    print(f"\n🌐 Distribution par source:")
    source_dist = df['source'].value_counts()
    for source, count in source_dist.items():
        pct = count / len(df) * 100
        bar = "█" * int(pct / 2)
        print(f"  {source:10}: {count:7,} ({pct:5.1f}%) {bar}")

    # 6. Statistiques texte
    print(f"\n✍️  Statistiques des textes:")
    df['text_length'] = df['text'].str.split().str.len()
    print(f"  Longueur moyenne: {df['text_length'].mean():.1f} mots")
    print(f"  Min: {df['text_length'].min()} mots")
    print(f"  Max: {df['text_length'].max()} mots")
    print(f"  Médiane: {df['text_length'].median():.1f} mots")
    print(f"  Std: {df['text_length'].std():.1f} mots")

    # 7. Vérification des valeurs de category
    print(f"\n✔️  Valeurs uniques dans 'category':")
    print(f"  {sorted(df['category'].unique())}")

    # 8. Exemples de textes
    print(f"\n📝 Exemples de textes nettoyés:")
    for idx in range(min(3, len(df))):
        cat = df.iloc[idx]['category']
        label = sentiment_map.get(cat, "Inconnu")
        text = df.iloc[idx]['text'][:80]
        print(f"  [{label}] {text}...")

    print("\n" + "=" * 60)
    print("  ✅ VALIDATION TERMINÉE!")
    print("=" * 60)

    return df


if __name__ == "__main__":
    df = load_dataset()
    validate_dataset(df)
