import pandas as pd

df = pd.read_csv('sms.tsv', sep='\t', header=None, names=['label', 'message'])
print(df.shape)
print(df['label'].value_counts())
print(df.head())

import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = ''.join(ch for ch in text if ch not in string.punctuation)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    return ' '.join(tokens)

df['clean_message'] = df['message'].apply(clean_text)
print(df[['message', 'clean_message']].head())

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

X_train, X_test, y_train, y_test = train_test_split(
    df['clean_message'], df['label_num'],
    test_size=0.2, random_state=42, stratify=df['label_num']
)

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Train shape:", X_train_tfidf.shape)
print("Test shape:", X_test_tfidf.shape)

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)
y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
print()
print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['ham', 'spam'], yticklabels=['ham', 'spam'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix — Spam Classifier')
plt.tight_layout()
plt.show()

import numpy as np

feature_names = vectorizer.get_feature_names_out()
spam_log_prob = model.feature_log_prob_[1]
top_spam_idx = np.argsort(spam_log_prob)[-20:]
top_spam_words = [feature_names[i] for i in top_spam_idx]

print("Top 20 words associated with spam:")
print(top_spam_words)

y_proba = model.predict_proba(X_test_tfidf)[:, 1]  # probability of being spam

y_pred_adjusted = (y_proba >= 0.3).astype(int)  # lower threshold from 0.5 to 0.3

print(classification_report(y_test, y_pred_adjusted, target_names=['ham', 'spam']))
print(confusion_matrix(y_test, y_pred_adjusted))