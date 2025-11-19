# RMP Sentiment Classifier 📊

A text classifier that predicts if professor reviews are positive or negative. Built this as a proof-of-concept for analyzing review patterns in my [Rate My Roommate](https://www.ratemyroommate.co/) platform.

## Why This Exists

Professor reviews have tons of data and the same sentiment patterns as roommate reviews - people either love them or want to warn others. Built this to understand review sentiment before scaling up Rate My Roommate.

## What It Does

- **Preprocesses review text** - lowercase, remove special chars, clean whitespace
- **Converts text to numbers** - TF-IDF vectorization (how important words are)
- **Classifies sentiment** - logistic regression for positive/negative
- **Shows what matters** - which words predict good vs bad reviews

### Results

| Metric | Score |
|--------|-------|
| Accuracy | 90.00% |
| Precision | 100.00% |
| Recall | 80.00% |
| F1-Score | 88.89% |

### Top Predictive Words

**Positive vibes**: great, actually, helpful, fair, engaging, best, teacher, cares, clear, loved

**Red flags**: students, ask, worst, class, avoid, whatsoever, just, teach, terrible, syllabus

## Tech Stack

- **Python** - because ML
- **scikit-learn** - TF-IDF vectorizer + logistic regression
- **pandas/numpy** - data wrangling
- **matplotlib/seaborn** - confusion matrix viz

## Setup

### Installation

```bash
git clone https://github.com/pashiav/rmp-sentiment-classifier.git
cd rmp-sentiment-classifier
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Run It

```bash
python rmp_sentiment_classifier.py
```

## How It Works

### Preprocessing
1. Lowercase everything
2. Yeet special characters and numbers
3. Remove extra whitespace

### TF-IDF Config
- Max 500 features
- Unigrams and bigrams (single words + word pairs)
- Ignores English stopwords (the, is, at, etc.)
- Ignores super rare and super common words

### Model
Logistic regression with L2 regularization. Works well for text, trains fast, and you can actually see which words matter (unlike neural nets).

## Project Structure

```
├── rmp_sentiment_classifier.py   # The actual classifier
├── confusion_matrix.png          # How well it did
└── README.md                     # You're reading it
```

## Future Ideas

- Scrape actual RMP data instead of synthetic reviews
- Try other models (SVM, random forest)
- Add neutral class for meh reviews
- Deploy as API for real-time predictions
- Apply to Rate My Roommate when we have enough reviews

## Applications

Same approach works for:
- Roommate reviews (the whole point)
- Course feedback
- Product reviews
- Anywhere people complain or praise things

## License

MIT - do whatever you want with it
