import pandas as pd
import numpy as np
import re
import nltk
import joblib  
import os     
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score

# Download all necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')

# Load the data
df_train = pd.read_csv('datasets/ASAP2_train_sourcetexts.csv')

# Define cleaning function
def nltk_with_pos_tagging(text):
    """Advanced cleaning: Keep only certain parts of speech"""
    if not isinstance(text, str):
        return ""
    
    # Tokenize
    tokens = word_tokenize(text.lower())
    
    # Get POS tags
    pos_tags = pos_tag(tokens)
    
    # Keep only nouns, verbs, adjectives, and adverbs (content words)
    content_words = []
    for word, tag in pos_tags:
        if tag.startswith(('NN', 'VB', 'JJ', 'RB')) and word.isalpha():
            # Lemmatize
            lemmatizer = WordNetLemmatizer()
            if tag.startswith('NN'):
                word = lemmatizer.lemmatize(word, pos='n')
            elif tag.startswith('VB'):
                word = lemmatizer.lemmatize(word, pos='v')
            elif tag.startswith('JJ'):
                word = lemmatizer.lemmatize(word, pos='a')
            else:
                word = lemmatizer.lemmatize(word)
            content_words.append(word)
    
    return ' '.join(content_words)

# Clean the text
print("Cleaning text...")
df_train['cleaned_text'] = df_train['full_text'].apply(nltk_with_pos_tagging)

# Extract text statistics
print("Extracting statistics...")
df_train['word_count'] = df_train['full_text'].apply(lambda x: len(word_tokenize(str(x))))
df_train['sentence_count'] = df_train['full_text'].apply(lambda x: len(nltk.sent_tokenize(str(x))))
df_train['avg_word_length'] = df_train['full_text'].apply(
    lambda x: np.mean([len(w) for w in word_tokenize(str(x))]) if len(word_tokenize(str(x))) > 0 else 0
)

# Create TF-IDF features
print("Creating TF-IDF features...")
tfidf = TfidfVectorizer(max_features=3000, stop_words='english')
X_tfidf = tfidf.fit_transform(df_train['cleaned_text'])
print(f"TF-IDF shape: {X_tfidf.shape}")

# Scale statistical features
print("Scaling statistical features...")
stat_features = df_train[['word_count', 'sentence_count', 'avg_word_length']].values
scaler = StandardScaler()
stat_features_scaled = scaler.fit_transform(stat_features)

# Combine features
print("Combining features...")
X_combined = hstack([X_tfidf, csr_matrix(stat_features_scaled)])
print(f"Combined features shape: {X_combined.shape}")

# Split the data
print("\nSplitting data...")
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X_combined, 
    df_train['score'].values, 
    df_train.index,
    test_size=0.2, 
    random_state=42,
    stratify=df_train['assignment']
)

# Train the model
print("Training Random Forest model...")
model = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
print("Evaluating model...")
y_pred = model.predict(X_test)
y_pred_rounded = np.round(y_pred).clip(1, 6)

qwk = cohen_kappa_score(y_test, y_pred_rounded, weights='quadratic')
print(f"\n✅ QWK Score with NLTK features: {qwk:.4f}")

# Feature importance
feature_names = tfidf.get_feature_names_out().tolist() + ['word_count', 'sentence_count', 'avg_word_length']
importances = model.feature_importances_

# Top 20 features
top_indices = np.argsort(importances)[-20:]
print("\n📊 Top 20 most important features:")
for idx in reversed(top_indices):
    print(f"{feature_names[idx]}: {importances[idx]:.4f}")

#: Check performance by assignment
print("\n📈 Performance by assignment:")
df_test = df_train.loc[idx_test].copy()
df_test['predictions'] = y_pred_rounded

for assignment in df_test['assignment'].unique():
    mask = df_test['assignment'] == assignment
    if mask.sum() > 0:
        qwk_assign = cohen_kappa_score(
            df_test.loc[mask, 'score'], 
            df_test.loc[mask, 'predictions'], 
            weights='quadratic'
        )
        print(f"Assignment {assignment}: QWK = {qwk_assign:.4f} (n={mask.sum()})")

print("\n💾 Saving model and components...")

# Create a models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

# Save the main model
joblib.dump(model, 'models/essay_scorer_model.pkl')
print("✅ Model saved to 'models/essay_scorer_model.pkl'")

# Save the preprocessing components
joblib.dump(tfidf, 'models/tfidf_vectorizer.pkl')
print("✅ TF-IDF vectorizer saved to 'models/tfidf_vectorizer.pkl'")

joblib.dump(scaler, 'models/feature_scaler.pkl')
print("✅ Scaler saved to 'models/feature_scaler.pkl'")

# Save the cleaning function (we'll need to define it again when loading)
# Also save any configuration
config = {
    'max_features': 3000,
    'feature_names': feature_names,
    'model_type': 'RandomForestRegressor',
    'n_estimators': 100
}
joblib.dump(config, 'models/config.pkl')
print("✅ Config saved to 'models/config.pkl'")

print("\n🎉 All components saved successfully!")