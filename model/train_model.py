"""
Entraînement du modèle avec TF-IDF + Machine Learning
Une approche plus légère que BERT pour les systèmes à ressources limitées
"""

import os
import pickle
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# Chemins
DATA_DIR = os.path.join("..", "data", "processed")
MODEL_DIR = os.path.join(".", "saved_model")

# Configuration
MAX_FEATURES = 10000
MAX_SAMPLES = 80000
TEST_SIZE = 0.2

def load_data():
    """Charger les données."""
    print("[INFO] Chargement des donnees...")
    
    df = pd.read_csv(f"{DATA_DIR}/clean_dataset.csv")
    
    # Limiter les échantillons
    if len(df) > MAX_SAMPLES:
        df = df.sample(n=MAX_SAMPLES, random_state=42)
    
    print(f"  Total: {len(df)} lignes")
    
    return df

def prepare_data(df):
    """Préparer les données pour l'entraînement."""
    print("\n[INFO] Preparation des donnees...")
    
    X = df['text'].values
    y = df['category'].values
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42, stratify=y
    )
    
    print(f"  Train: {len(X_train)} lignes")
    print(f"  Test: {len(X_test)} lignes")
    
    return X_train, X_test, y_train, y_test

def create_vectorizer():
    """Créer le vectorizer TF-IDF."""
    print("\n[INFO] Creation du vectorizer TF-IDF...")
    
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )
    
    return vectorizer

def train_models(X_train, y_train, vectorizer):
    """Entraîner plusieurs modèles."""
    print("\n[INFO] Entrainement des modeles...")
    
    # Vectoriser les données
    print("  Vectorisation...")
    X_train_vec = vectorizer.fit_transform(X_train)
    print(f"    Features: {X_train_vec.shape[1]}")
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced'),
        'Linear SVC': LinearSVC(max_iter=1000, C=1.0, class_weight='balanced'),
        'Multinomial NB': MultinomialNB(alpha=0.1),
    }
    
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n  Entraînement: {name}")
        start_time = time.time()
        
        model.fit(X_train_vec, y_train)
        
        elapsed = time.time() - start_time
        print(f"    Temps: {elapsed:.1f}s")
        
        trained_models[name] = model
    
    return trained_models, vectorizer

def evaluate_models(models, X_test, y_test, vectorizer):
    """Évaluer les modèles."""
    print("\n" + "=" * 60)
    print("  ÉVALUATION DES MODÈLES")
    print("=" * 60)
    
    X_test_vec = vectorizer.transform(X_test)
    
    results = {}
    
    for name, model in models.items():
        print(f"\n[EVAL] {name}:")
        
        y_pred = model.predict(X_test_vec)
        
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        
        print("\n  Classification Report:")
        label_names = ['Négatif', 'Neutre', 'Positif']
        print(classification_report(y_test, y_pred, target_names=label_names))
        
        results[name] = {
            'accuracy': accuracy,
            'f1': f1,
            'model': model
        }
    
    return results

def select_best_model(results):
    """Sélectionner le meilleur modèle."""
    best_name = max(results, key=lambda x: results[x]['f1'])
    best_model = results[best_name]['model']
    
    print(f"\n[BEST] Meilleur modele: {best_name}")
    print(f"   F1 Score: {results[best_name]['f1']:.4f}")
    
    return best_name, best_model

def save_model(best_name, best_model, vectorizer):
    """Sauvegarder le modèle."""
    print("\n[INFO] Sauvegarde du modele...")
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Sauvegarder le modèle
    model_path = f"{MODEL_DIR}/sentiment_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
    
    # Sauvegarder le vectorizer
    vectorizer_path = f"{MODEL_DIR}/vectorizer.pkl"
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    
    # Sauvegarder les métadonnées
    metadata = {
        'model_name': best_name,
        'max_features': MAX_FEATURES,
        'ngram_range': '(1, 2)',
        'label_mapping': {-1: 'Négatif', 0: 'Neutre', 1: 'Positif'}
    }
    
    metadata_path = f"{MODEL_DIR}/metadata.pkl"
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"  Modèle: {model_path}")
    print(f"  Vectorizer: {vectorizer_path}")
    print(f"  Métadonnées: {metadata_path}")

def main():
    """Fonction principale."""
    print("=" * 60)
    print("  ENTRAÎNEMENT DU MODÈLE DE SENTIMENT")
    print("=" * 60)
    
    # Charger les données
    df = load_data()
    
    # Préparer les données
    X_train, X_test, y_train, y_test = prepare_data(df)
    
    # Créer le vectorizer
    vectorizer = create_vectorizer()
    
    # Entraîner les modèles
    models, vectorizer = train_models(X_train, y_train, vectorizer)
    
    # Évaluer les modèles
    results = evaluate_models(models, X_test, y_test, vectorizer)
    
    # Sélectionner le meilleur modèle
    best_name, best_model = select_best_model(results)
    
    # Sauvegarder le modèle
    save_model(best_name, best_model, vectorizer)
    
    print("\n" + "=" * 60)
    print("  ENTRAINEMENT TERMINE!")
    print("=" * 60)

if __name__ == "__main__":
    main()