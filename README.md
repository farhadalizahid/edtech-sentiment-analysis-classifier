# EdTech Feedback Sentiment Analysis

An end-to-end sentiment classification pipeline for educational platform feedback. It covers dataset creation, exploratory analysis, text preprocessing, TF-IDF vectorization, a Logistic Regression classifier, and model evaluation.

## Pipeline

1. **Dataset creation**: 40 balanced feedback samples (20 positive, 20 negative) saved to CSV
2. **Exploratory data analysis**: sentiment distribution, text length statistics, plots
3. **Preprocessing**: lowercasing, URL/mention/hashtag removal, punctuation removal, stratified 80/20 train-test split
4. **TF-IDF vectorization**: unigrams + bigrams, `max_features=1000`, `min_df=2`, `max_df=0.8`, English stopwords removed
5. **Classification**: Logistic Regression (`liblinear`, `C=1.0`)
6. **Evaluation**: accuracy, precision, recall, F1, confusion matrix, specificity, probability distribution, feature coefficients

## Project Structure

```
├── data/
│   ├── edtech_feedback.csv
│   ├── train_data.csv
│   └── test_data.csv
├── models/
│   ├── tfidf_vectorizer.pkl
│   └── logistic_classifier.pkl
├── results/
│   ├── sentiment_distribution.png
│   ├── text_length_analysis.png
│   ├── model_performance.png
│   └── feature_importance.csv
└── README.md
```

## Tech Stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, joblib

## Setup

```bash
git clone https://github.com/<your-username>/edtech-feedback-sentiment-analysis.git
cd edtech-feedback-sentiment-analysis
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

Run the steps in order: dataset creation, EDA, preprocessing, TF-IDF, training, evaluation.

## Key Takeaways

- TF-IDF with bigrams captures phrases like `customer support` and `slow crashes`
- Logistic Regression coefficients show which words push a review positive or negative
- Saving the vectorizer and model with joblib lets you reuse them without retraining
- The dataset is tiny and synthetic, so scores show the workflow, not real-world performance

## Next Steps

- Use a larger real-world dataset
- Add cross-validation and hyperparameter tuning (`GridSearchCV`)
- Compare with Naive Bayes and SVM
- Wrap the model in a simple Flask API and deploy it on AWS

## Author

**Farhad Ali Zahid**
AI Operations student | Linux, AWS, Cloud, DevOps

[LinkedIn](https://www.linkedin.com/in/farhad-ali-zahid-99a846446)
