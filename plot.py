import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, cohen_kappa_score
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

# Download necessary NLTK data if not already downloaded
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

print("🔄 Loading trained model and components...")

# Load the saved model and components
model = joblib.load('models/essay_scorer_model.pkl')
tfidf = joblib.load('models/tfidf_vectorizer.pkl')
scaler = joblib.load('models/feature_scaler.pkl')
config = joblib.load('models/config.pkl')

print(f"✅ Model loaded successfully!")
print(f"📊 Model type: {config['model_type']}")
print(f"🌳 Number of trees: {config['n_estimators']}")

# Define the same cleaning function used during training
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

# Load the test data (or use the original training data)
print("\n🔄 Loading data for predictions...")
df_train = pd.read_csv('datasets/ASAP2_train_sourcetexts.csv')

# Process the data
print("🔄 Processing text data...")
df_train['cleaned_text'] = df_train['full_text'].apply(nltk_with_pos_tagging)

print("🔄 Extracting statistics...")
df_train['word_count'] = df_train['full_text'].apply(lambda x: len(word_tokenize(str(x))))
df_train['sentence_count'] = df_train['full_text'].apply(lambda x: len(nltk.sent_tokenize(str(x))))
df_train['avg_word_length'] = df_train['full_text'].apply(
    lambda x: np.mean([len(w) for w in word_tokenize(str(x))]) if len(word_tokenize(str(x))) > 0 else 0
)

print("🔄 Creating features...")
X_tfidf = tfidf.transform(df_train['cleaned_text'])
stat_features = df_train[['word_count', 'sentence_count', 'avg_word_length']].values
stat_features_scaled = scaler.transform(stat_features)
X_combined = hstack([X_tfidf, csr_matrix(stat_features_scaled)])

# Get predictions
print("🔄 Making predictions...")
y_true = df_train['score'].values
y_pred = model.predict(X_combined)
y_pred_rounded = np.round(y_pred).clip(1, 6)

# Calculate QWK score
qwk = cohen_kappa_score(y_true, y_pred_rounded, weights='quadratic')
print(f"\n✅ QWK Score on full dataset: {qwk:.4f}")

# ============================================
# PLOT 1: Feature Importance
# ============================================
print("\n📊 Creating Feature Importance Plot...")

feature_names = tfidf.get_feature_names_out().tolist() + ['word_count', 'sentence_count', 'avg_word_length']
importances = model.feature_importances_

# Get top 30 features
top_n = 30
top_indices = np.argsort(importances)[-top_n:]

plt.figure(figsize=(12, 8))
plt.barh(range(top_n), importances[top_indices])
plt.yticks(range(top_n), [feature_names[i] for i in top_indices])
plt.xlabel('Feature Importance')
plt.title(f'Top {top_n} Most Important Features - Random Forest')
plt.tight_layout()
plt.savefig('models/feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# PLOT 2: Confusion Matrix
# ============================================
print("\n📊 Creating Confusion Matrix Plot...")

cm = confusion_matrix(y_true, y_pred_rounded)

plt.figure(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(1, 7))
disp.plot(cmap='Blues', values_format='d')
plt.title(f'Confusion Matrix - Random Forest (QWK: {qwk:.4f})')
plt.xlabel('Predicted Score')
plt.ylabel('Actual Score')
plt.tight_layout()
plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# PLOT 3: Normalized Confusion Matrix
# ============================================
print("\n📊 Creating Normalized Confusion Matrix Plot...")

cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(10, 8))
sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', 
            xticklabels=range(1, 7), yticklabels=range(1, 7))
plt.title('Normalized Confusion Matrix (by row)')
plt.xlabel('Predicted Score')
plt.ylabel('Actual Score')
plt.tight_layout()
plt.savefig('models/confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# PLOT 4: Prediction Distribution
# ============================================
print("\n📊 Creating Prediction Distribution Plot...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Distribution of actual scores
axes[0].hist(y_true, bins=6, alpha=0.7, color='blue', edgecolor='black', align='left')
axes[0].set_xlabel('Score')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Distribution of Actual Scores')
axes[0].set_xticks(range(1, 7))

# Distribution of predicted scores
axes[1].hist(y_pred_rounded, bins=6, alpha=0.7, color='green', edgecolor='black', align='left')
axes[1].set_xlabel('Score')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Distribution of Predicted Scores')
axes[1].set_xticks(range(1, 7))

# Comparison scatter plot
axes[2].scatter(y_true, y_pred, alpha=0.3, color='purple')
axes[2].plot([1, 6], [1, 6], 'r--', alpha=0.8, label='Perfect Prediction')
axes[2].set_xlabel('Actual Score')
axes[2].set_ylabel('Predicted Score')
axes[2].set_title('Actual vs Predicted Scores')
axes[2].set_xlim(0.5, 6.5)
axes[2].set_ylim(0.5, 6.5)
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('models/distribution_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# PLOT 5: Error Analysis
# ============================================
print("\n📊 Creating Error Analysis Plot...")

errors = y_pred - y_true
absolute_errors = np.abs(errors)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Error distribution
axes[0, 0].hist(errors, bins=30, alpha=0.7, color='orange', edgecolor='black')
axes[0, 0].set_xlabel('Prediction Error')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Distribution of Prediction Errors')
axes[0, 0].axvline(x=0, color='red', linestyle='--', alpha=0.8)

# Absolute error by actual score
for score in range(1, 7):
    mask = y_true == score
    if mask.sum() > 0:
        axes[0, 1].boxplot(absolute_errors[mask], positions=[score], widths=0.6)
axes[0, 1].set_xlabel('Actual Score')
axes[0, 1].set_ylabel('Absolute Error')
axes[0, 1].set_title('Absolute Error by Actual Score')
axes[0, 1].set_xticks(range(1, 7))

# Confusion matrix of errors (how far off predictions are)
error_distance = np.zeros((6, 6))
for i in range(6):
    for j in range(6):
        error_distance[i, j] = np.sum((y_true == i+1) & (y_pred_rounded == j+1))

im = axes[1, 0].imshow(error_distance, cmap='YlOrRd', interpolation='nearest')
axes[1, 0].set_xticks(range(6))
axes[1, 0].set_yticks(range(6))
axes[1, 0].set_xticklabels(range(1, 7))
axes[1, 0].set_yticklabels(range(1, 7))
axes[1, 0].set_xlabel('Predicted Score')
axes[1, 0].set_ylabel('Actual Score')
axes[1, 0].set_title('Error Distance Matrix')
plt.colorbar(im, ax=axes[1, 0])

# Cumulative accuracy within certain error thresholds
thresholds = [0, 0.5, 1, 1.5, 2, 2.5, 3]
accuracy_within = []
for threshold in thresholds:
    accuracy_within.append(np.mean(np.abs(errors) <= threshold) * 100)

axes[1, 1].plot(thresholds, accuracy_within, 'bo-')
axes[1, 1].set_xlabel('Error Threshold')
axes[1, 1].set_ylabel('Accuracy (%)')
axes[1, 1].set_title('Accuracy Within Error Threshold')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].set_xticks(thresholds)

plt.tight_layout()
plt.savefig('models/error_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# PLOT 6: Random Forest Tree Visualization (first tree)
# ============================================
print("\n📊 Creating Random Forest Tree Visualization...")

# Plot the first tree in the forest (simplified view)
from sklearn.tree import plot_tree

plt.figure(figsize=(20, 10))
plot_tree(model.estimators_[0], 
          max_depth=3,  # Limit depth for readability
          feature_names=feature_names,
          filled=True, 
          rounded=True,
          fontsize=8)
plt.title('First Decision Tree in Random Forest (Limited to depth 3)')
plt.tight_layout()
plt.savefig('models/sample_tree.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# Print Summary Statistics
# ============================================
print("\n" + "="*50)
print("📊 MODEL PERFORMANCE SUMMARY")
print("="*50)

# Calculate metrics
accuracy = np.mean(y_true == y_pred_rounded)
accuracy_within_1 = np.mean(np.abs(y_true - y_pred_rounded) <= 1)
accuracy_within_0_5 = np.mean(np.abs(y_true - y_pred) <= 0.5)

print(f"Model Type: {config['model_type']}")
print(f"Number of Trees: {config['n_estimators']}")
print(f"QWK Score: {qwk:.4f}")
print(f"Exact Accuracy: {accuracy:.4f}")
print(f"Accuracy within ±1 point: {accuracy_within_1:.4f}")
print(f"Accuracy within ±0.5 point: {accuracy_within_0_5:.4f}")
print(f"Mean Absolute Error: {np.mean(np.abs(y_true - y_pred_rounded)):.4f}")
print(f"RMSE: {np.sqrt(np.mean((y_true - y_pred_rounded)**2)):.4f}")

print("\n✅ All plots saved to 'models/' directory!")
print("   - feature_importance.png")
print("   - confusion_matrix.png")
print("   - confusion_matrix_normalized.png")
print("   - distribution_comparison.png")
print("   - error_analysis.png")
print("   - sample_tree.png")