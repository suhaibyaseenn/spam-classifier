# Spam Email Classifier

A Naive Bayes classifier that detects spam SMS messages using NLP preprocessing and TF-IDF vectorization.

## Dataset

[SMS Spam Collection](https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv) — 5,572 labeled SMS messages (4,825 ham, 747 spam).

## Project Workflow

1. **Text Preprocessing** — lowercased text, removed punctuation, tokenized with NLTK, removed stopwords
2. **Feature Extraction** — TF-IDF vectorization (7,102 unique terms)
3. **Modeling** — trained a `MultinomialNB` classifier on an 80/20 stratified train/test split
4. **Evaluation** — assessed with accuracy, precision, recall, F1-score, and a confusion matrix
5. **Threshold Tuning** — explored adjusting the classification threshold to improve spam recall

## Results

| Threshold | Accuracy | Spam Precision | Spam Recall |
|-----------|----------|-----------------|-------------|
| 0.5 (default) | 96.3% | 100% | 72% |
| 0.3 | 97.0% | 98% | 81% |

At the default threshold, the model never misclassifies ham as spam (100% precision) but misses some spam. Lowering the decision threshold trades a small amount of ham precision for a meaningfully higher spam catch rate — a classic precision/recall tradeoff worth tuning based on real-world priorities.

## Most Spam-Indicative Words

`free`, `call`, `txt`, `claim`, `prize`, `urgent`, `win`, `cash`, `mobile`, `stop`, `reply`, `guaranteed`, `nokia`

## Tech Stack

Python, Pandas, NumPy, scikit-learn, NLTK, Matplotlib, Seaborn

## How to Run

\`\`\`bash
pip install -r requirements.txt
python main.py
\`\`\`

## Possible Improvements

- Try other models (Logistic Regression, SVM) for comparison
- Use n-grams (bigrams/trigrams) instead of single words
- Address class imbalance with techniques like SMOTE
- Build a simple web interface to classify messages interactively