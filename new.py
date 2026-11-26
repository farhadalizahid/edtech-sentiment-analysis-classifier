import os
import re
import string
import random

import matplotlib
matplotlib.use('Agg')  # server has no screen, so save plots to files only
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report,
                             confusion_matrix, roc_curve, auc)

# Create all folders the script needs
os.makedirs('data', exist_ok=True)
os.makedirs('results', exist_ok=True)
os.makedirs('models', exist_ok=True)

# ======================================================================
# 1. CREATE DATASET
# ======================================================================
positive_feedback = [
    "This learning platform is amazing! My students love the interactive features.",
    "Great user interface and easy navigation. Highly recommend for educators.",
    "The video lessons are clear and engaging. Students show improved performance.",
    "Excellent customer support and regular updates. Very satisfied with the service.",
    "Interactive quizzes make learning fun and effective for my classroom.",
    "The analytics dashboard helps me track student progress efficiently.",
    "Love the collaborative features that allow students to work together.",
    "The mobile app works perfectly and students can learn anywhere.",
    "Content is well-structured and aligns with curriculum standards.",
    "The gamification elements keep students motivated and engaged.",
    "Easy to integrate with our existing school management system.",
    "The assessment tools are comprehensive and save me lots of time.",
    "Students enjoy the personalized learning paths and adaptive content.",
    "The platform is reliable and rarely experiences downtime.",
    "Great value for money compared to other educational platforms.",
    "The reporting features help me communicate progress to parents effectively.",
    "Students have shown significant improvement since using this platform.",
    "The content library is extensive and covers all required topics.",
    "User-friendly design makes it easy for both teachers and students.",
    "The platform adapts well to different learning styles and needs."
]

negative_feedback = [
    "The platform is too slow and crashes frequently during lessons.",
    "Very confusing interface. Students struggle to navigate the system.",
    "Poor customer service response time. Issues take weeks to resolve.",
    "The content is outdated and doesn't match current curriculum standards.",
    "Too expensive for the limited features provided. Not worth the cost.",
    "The mobile app is buggy and doesn't sync properly with the web version.",
    "Lack of interactive elements makes the lessons boring for students.",
    "The assessment tools are limited and don't provide detailed feedback.",
    "Difficult to integrate with our school's existing technology infrastructure.",
    "The platform lacks essential features that competitors offer.",
    "Students complain about the complicated login process and frequent logouts.",
    "The video quality is poor and audio often cuts out during presentations.",
    "Limited customization options for different grade levels and subjects.",
    "The analytics are basic and don't provide actionable insights.",
    "Frequent technical issues disrupt classroom activities and learning.",
    "The content is not engaging enough to hold student attention.",
    "Poor accessibility features for students with special needs.",
    "The platform doesn't work well with older devices in our school.",
    "Lack of offline functionality makes it unusable in areas with poor internet.",
    "The grading system is inflexible and doesn't match our school's requirements."
]

data = []
labels = []

# Add positive feedback
for feedback in positive_feedback:
    data.append(feedback)
    labels.append(1)  # 1 for positive

# Add negative feedback
for feedback in negative_feedback:
    data.append(feedback)
    labels.append(0)  # 0 for negative

print(f"Positive feedback: {sum(labels)} entries")
print(f"Negative feedback: {len(labels) - sum(labels)} entries")

df = pd.DataFrame({'review': data, 'sentiment': labels})
df.to_csv('data/edtech_feedback.csv', index=False)
print("Dataset saved to data/edtech_feedback.csv")

# ======================================================================
# 2. EXPLORE DATASET
# ======================================================================
df = pd.read_csv('data/edtech_feedback.csv')

print("\n=== DATASET OVERVIEW ===")
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\n=== FIRST 5 ROWS ===")
print(df.head())

print("\n=== DATASET INFO ===")
df.info()

print("\n=== SENTIMENT DISTRIBUTION ===")
sentiment_counts = df['sentiment'].value_counts().sort_index()  # 0 first, then 1
print(sentiment_counts)
print(f"Positive feedback: {sentiment_counts[1]} ({sentiment_counts[1]/len(df)*100:.1f}%)")
print(f"Negative feedback: {sentiment_counts[0]} ({sentiment_counts[0]/len(df)*100:.1f}%)")

# Visualize sentiment distribution
plt.figure(figsize=(12, 5))
sentiment_labels = ['Negative', 'Positive']
colors = ['#ff6b6b', '#4ecdc4']

plt.subplot(1, 2, 1)
plt.pie(sentiment_counts.values, labels=sentiment_labels, autopct='%1.1f%%', colors=colors)
plt.title('Sentiment Distribution')

plt.subplot(1, 2, 2)
plt.bar(sentiment_labels, sentiment_counts.values, color=colors)
plt.title('Sentiment Counts')
plt.ylabel('Number of Feedback')

plt.tight_layout()
plt.savefig('results/sentiment_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n=== SAMPLE FEEDBACK BY SENTIMENT ===")
print("\nPositive Feedback Examples:")
positive_samples = df[df['sentiment'] == 1]['review'].head(3)
for i, feedback in enumerate(positive_samples, 1):
    print(f"{i}. {feedback}")

print("\nNegative Feedback Examples:")
negative_samples = df[df['sentiment'] == 0]['review'].head(3)
for i, feedback in enumerate(negative_samples, 1):
    print(f"{i}. {feedback}")

# Text length analysis
df['text_length'] = df['review'].str.len()
print("\n=== TEXT LENGTH STATISTICS ===")
print(f"Average text length: {df['text_length'].mean():.1f} characters")
print(f"Minimum text length: {df['text_length'].min()} characters")
print(f"Maximum text length: {df['text_length'].max()} characters")

# Text length by sentiment
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
df[df['sentiment'] == 1]['text_length'].hist(bins=15, alpha=0.7, label='Positive', color='#4ecdc4')
df[df['sentiment'] == 0]['text_length'].hist(bins=15, alpha=0.7, label='Negative', color='#ff6b6b')
plt.xlabel('Text Length (characters)')
plt.ylabel('Frequency')
plt.title('Text Length Distribution by Sentiment')
plt.legend()

plt.subplot(1, 2, 2)
sns.boxplot(data=df, x='sentiment', y='text_length')
plt.xlabel('Sentiment (0=Negative, 1=Positive)')
plt.ylabel('Text Length (characters)')
plt.title('Text Length by Sentiment')

plt.tight_layout()
plt.savefig('results/text_length_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

# ======================================================================
# 3. PREPROCESS TEXT AND SPLIT DATA
# ======================================================================
def preprocess_text(text):
    """Preprocess text data for sentiment analysis"""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ' '.join(text.split())
    return text

df = pd.read_csv('data/edtech_feedback.csv')

print("\n=== TEXT PREPROCESSING ===")
print("Original text example:")
print(df['review'].iloc[0])

df['processed_feedback'] = df['review'].apply(preprocess_text)

print("\nProcessed text example:")
print(df['processed_feedback'].iloc[0])

X = df['processed_feedback']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n=== DATA SPLIT ===")
print(f"Training set size: {len(X_train)} samples")
print(f"Testing set size: {len(X_test)} samples")
print(f"Training positive samples: {sum(y_train)}")
print(f"Training negative samples: {len(y_train) - sum(y_train)}")
print(f"Testing positive samples: {sum(y_test)}")
print(f"Testing negative samples: {len(y_test) - sum(y_test)}")

train_df = pd.DataFrame({'feedback': X_train, 'sentiment': y_train})
test_df = pd.DataFrame({'feedback': X_test, 'sentiment': y_test})

train_df.to_csv('data/train_data.csv', index=False)
test_df.to_csv('data/test_data.csv', index=False)

print("\nPreprocessed data saved to:")
print("- data/train_data.csv")
print("- data/test_data.csv")

# ======================================================================
# 4. TF-IDF VECTORIZATION
# ======================================================================
train_df = pd.read_csv('data/train_data.csv')
test_df = pd.read_csv('data/test_data.csv')

print("\n=== TF-IDF VECTORIZATION ===")

tfidf_vectorizer = TfidfVectorizer(
    max_features=1000,      # Use top 1000 most frequent words
    min_df=2,               # Word must appear in at least 2 documents
    max_df=0.8,             # Ignore words in more than 80% of documents
    ngram_range=(1, 2),     # Unigrams and bigrams
    stop_words='english'    # Remove common English stop words
)

print("Fitting TF-IDF vectorizer on training data...")
X_train_tfidf = tfidf_vectorizer.fit_transform(train_df['feedback'])
X_test_tfidf = tfidf_vectorizer.transform(test_df['feedback'])

print(f"Training data shape after TF-IDF: {X_train_tfidf.shape}")
print(f"Testing data shape after TF-IDF: {X_test_tfidf.shape}")
print(f"Vocabulary size: {len(tfidf_vectorizer.vocabulary_)}")

feature_names = tfidf_vectorizer.get_feature_names_out()
print(f"\nSample features (first 20): {feature_names[:20]}")
print(f"Sample features (last 20): {feature_names[-20:]}")

mean_tfidf_scores = np.array(X_train_tfidf.mean(axis=0)).flatten()
feature_importance = list(zip(feature_names, mean_tfidf_scores))
feature_importance.sort(key=lambda x: x[1], reverse=True)

print("\n=== TOP 20 MOST IMPORTANT FEATURES ===")
for i, (feature, score) in enumerate(feature_importance[:20], 1):
    print(f"{i:2d}. {feature:<20} (TF-IDF: {score:.4f})")

print("\n=== FEATURE ANALYSIS BY SENTIMENT ===")

positive_mask = (train_df['sentiment'] == 1).values
negative_mask = (train_df['sentiment'] == 0).values

X_train_positive = X_train_tfidf[positive_mask]
X_train_negative = X_train_tfidf[negative_mask]

positive_mean = np.array(X_train_positive.mean(axis=0)).flatten()
negative_mean = np.array(X_train_negative.mean(axis=0)).flatten()

positive_features = []
negative_features = []

for i, feature in enumerate(feature_names):
    pos_score = positive_mean[i]
    neg_score = negative_mean[i]

    if pos_score > neg_score and pos_score > 0.01:
        positive_features.append((feature, pos_score, pos_score - neg_score))
    elif neg_score > pos_score and neg_score > 0.01:
        negative_features.append((feature, neg_score, neg_score - pos_score))

positive_features.sort(key=lambda x: x[2], reverse=True)
negative_features.sort(key=lambda x: x[2], reverse=True)

print("\nTop 10 features associated with POSITIVE sentiment:")
for i, (feature, score, diff) in enumerate(positive_features[:10], 1):
    print(f"{i:2d}. {feature:<20} (Score: {score:.4f}, Diff: +{diff:.4f})")

print("\nTop 10 features associated with NEGATIVE sentiment:")
for i, (feature, score, diff) in enumerate(negative_features[:10], 1):
    print(f"{i:2d}. {feature:<20} (Score: {score:.4f}, Diff: +{diff:.4f})")

joblib.dump(tfidf_vectorizer, 'models/tfidf_vectorizer.pkl')
joblib.dump(X_train_tfidf, 'models/X_train_tfidf.pkl')
joblib.dump(X_test_tfidf, 'models/X_test_tfidf.pkl')

print("\nTF-IDF vectorizer and transformed data saved to models/ directory")

# ======================================================================
# 5. LOGISTIC REGRESSION CLASSIFIER
# ======================================================================
print("\n=== LOGISTIC REGRESSION CLASSIFIER ===")

train_df = pd.read_csv('data/train_data.csv')
test_df = pd.read_csv('data/test_data.csv')

X_train_tfidf = joblib.load('models/X_train_tfidf.pkl')
X_test_tfidf = joblib.load('models/X_test_tfidf.pkl')

y_train = train_df['sentiment']
y_test = test_df['sentiment']

print(f"Training data shape: {X_train_tfidf.shape}")
print(f"Testing data shape: {X_test_tfidf.shape}")

logistic_classifier = LogisticRegression(
    C=1.0,
    max_iter=1000,
    random_state=42,
    solver='liblinear'
)

print("\nTraining Logistic Regression classifier...")
logistic_classifier.fit(X_train_tfidf, y_train)

y_train_pred = logistic_classifier.predict(X_train_tfidf)
y_test_pred = logistic_classifier.predict(X_test_tfidf)
y_test_proba = logistic_classifier.predict_proba(X_test_tfidf)

print("Training completed successfully!")

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)

print("\n=== MODEL PERFORMANCE ===")
print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Testing Accuracy:  {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Testing Precision: {test_precision:.4f} ({test_precision*100:.2f}%)")
print(f"Testing Recall:    {test_recall:.4f} ({test_recall*100:.2f}%)")
print(f"Testing F1-Score:  {test_f1:.4f} ({test_f1*100:.2f}%)")

print("\n=== DETAILED CLASSIFICATION REPORT ===")
class_names = ['Negative', 'Positive']
print(classification_report(y_test, y_test_pred, target_names=class_names))

cm = confusion_matrix(y_test, y_test_pred)
print("\n=== CONFUSION MATRIX ===")
print("Actual vs Predicted:")
print("                Predicted")
print("Actual    Negative  Positive")
print(f"Negative     {cm[0,0]:3d}      {cm[0,1]:3d}")
print(f"Positive     {cm[1,0]:3d}      {cm[1,1]:3d}")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')

plt.subplot(1, 2, 2)
positive_probs = y_test_proba[:, 1]
plt.hist(positive_probs[y_test == 0], bins=20, alpha=0.7, label='Negative Actual', color='red')
plt.hist(positive_probs[y_test == 1], bins=20, alpha=0.7, label='Positive Actual', color='green')
plt.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold')
plt.xlabel('Predicted Probability of Positive Sentiment')
plt.ylabel('Frequency')
plt.title('Prediction Probability Distribution')
plt.legend()

plt.tight_layout()
plt.savefig('results/model_performance.png', dpi=300, bbox_inches='tight')
plt.close()

joblib.dump(logistic_classifier, 'models/logistic_classifier.pkl')
print("\nTrained model saved to models/logistic_classifier.pkl")

tfidf_vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
feature_names = tfidf_vectorizer.get_feature_names_out()
coefficients = logistic_classifier.coef_[0]

feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'coefficient': coefficients,
    'abs_coefficient': np.abs(coefficients)
}).sort_values('abs_coefficient', ascending=False).reset_index(drop=True)

print("\n=== TOP 15 MOST IMPORTANT FEATURES ===")
print("(Positive coefficients indicate positive sentiment, negative indicate negative sentiment)")
for rank, row in enumerate(feature_importance_df.head(15).itertuples(), 1):
    sentiment_indicator = "-> POSITIVE" if row.coefficient > 0 else "-> NEGATIVE"
    print(f"{rank:2d}. {row.feature:<20} (Coef: {row.coefficient:+.4f}) {sentiment_indicator}")

feature_importance_df.to_csv('results/feature_importance.csv', index=False)
print("\nFeature importance saved to results/feature_importance.csv")

# ======================================================================
# 6. COMPREHENSIVE MODEL EVALUATION
# ======================================================================
print("\n=== COMPREHENSIVE MODEL EVALUATION ===")

test_df = pd.read_csv('data/test_data.csv')
X_test_tfidf = joblib.load('models/X_test_tfidf.pkl')
logistic_classifier = joblib.load('models/logistic_classifier.pkl')

y_test = test_df['sentiment']
y_test_pred = logistic_classifier.predict(X_test_tfidf)
y_test_proba = logistic_classifier.predict_proba(X_test_tfidf)

accuracy = accuracy_score(y_test, y_test_pred)
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)

precision_per_class = precision_score(y_test, y_test_pred, average=None)
recall_per_class = recall_score(y_test, y_test_pred, average=None)
f1_per_class = f1_score(y_test, y_test_pred, average=None)

print("=== OVERALL PERFORMANCE METRICS ===")
print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")

print("\n=== PER-CLASS PERFORMANCE ===")
class_names = ['Negative', 'Positive']
for i, class_name in enumerate(class_names):
    print(f"{class_name} Class:")
    print(f"  Precision: {precision_per_class[i]:.4f} ({precision_per_class[i]*100:.2f}%)")
    print(f"  Recall:    {recall_per_class[i]:.4f} ({recall_per_class[i]*100:.2f}%)")
    print(f"  F1-Score:  {f1_per_class[i]:.4f} ({f1_per_class[i]*100:.2f}%)")

cm = confusion_matrix(y_test, y_test_pred)
tn, fp, fn, tp = cm.ravel()

print("\n=== CONFUSION MATRIX BREAKDOWN ===")
print(f"True Negatives (TN):  {tn}")
print(f"False Positives (FP): {fp}")
print(f"False Negatives (FN): {fn}")
print(f"True Positives (TP):  {tp}")

specificity = tn / (tn + fp)  # True Negative Rate
sensitivity = tp / (tp + fn)  # Same as recall

print("\n=== ADDITIONAL METRICS ===")
print(f"Sensitivity (True Positive Rate):  {sensitivity:.4f} ({sensitivity*100:.2f}%)")
print(f"Specificity (True Negative Rate):  {specificity:.4f} ({specificity*100:.2f}%)")
print(f"False Positive Rate: {fp/(fp+tn):.4f} ({fp/(fp+tn)*100:.2f}%)")
print(f"False Negative Rate: {fn/(fn+tp):.4f} ({fn/(fn+tp)*100:.2f}%)")

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_test_proba[:, 1])
roc_auc = auc(fpr, tpr)
print(f"\nROC AUC: {roc_auc:.4f}")

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random guess')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('results/roc_curve.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nROC curve saved to results/roc_curve.png")
