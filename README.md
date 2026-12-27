# IMDB Sentiment Analysis

A project using natural language processing (NLP) to categorize IMDB movie reviews as either favorable or negative. By contrasting an LSTM neural network with a Logistic Regression model, this study investigates both conventional machine learning and deep learning techniques.

## Overview

Building a binary sentiment classifier that could recognize the sentiment conveyed in movie reviews was the aim of this project.

Two methods were used and assessed:
TF-IDF feature extraction is used in a conventional machine learning model called logistic regression.
The LSTM is a recurrent neural network that processes word sequences and is built with PyTorch.

To ensure a fair comparison, both models were assessed using the same training and validation split.

## Dataset

The project uses a dataset containing 50,000 IMDB movie reviews labeled as either positive or negative.

Each review is treated as a text classification sample, with its corresponding sentiment serving as the target label.

## Data Preprocessing

The following preprocessing steps were applied to the reviews:

1. Removed HTML tags.
2. Converted text to lowercase.
3. Tokenized reviews using spaCy.
4. Removed stop words.
5. Split the dataset into training, validation, and test sets.

The final split was:

| Dataset | Samples | Percentage |
|---|---:|---:|
| Training | 32,000 | 64% |
| Validation | 8,000 | 16% |
| Test | 10,000 | 20% |

The test set was kept separate during model development and used for the final evaluation.

## Models

### 1. Logistic Regression

The baseline model uses TF-IDF (Term Frequency-Inverse Document Frequency) to convert text into numerical features.

The resulting feature vectors are passed into a Logistic Regression classifier to predict the sentiment of each review.

**Configuration:**
- Feature extraction: `TfidfVectorizer`
- Minimum document frequency: `min_df=5`
- Classifier: `LogisticRegression`
- Maximum iterations: `1000`

### 2. Long Short-Term Memory (LSTM)

The second model uses an LSTM neural network implemented in PyTorch.

Unlike the TF-IDF approach, the LSTM processes reviews as sequences of word indices. An embedding layer converts these indices into dense vector representations before they are passed through the recurrent network.

**Architecture:**
- Embedding layer: 250 dimensions
- LSTM hidden size: 128
- Fully connected output layer: 2 classes

The output represents the two sentiment classes: negative and positive.

## Model Comparison

Both models were evaluated on the validation set.

| Metric | Logistic Regression | LSTM |
|---|---:|---:|
| Accuracy | 88.91% | 85.84% |
| Precision | 87.32% | 84.43% |
| Recall | 91.05% | 87.88% |
| F1 Score | 89.14% | 86.12% |
| ROC-AUC | 95.79% | 92.72% |

Logistic Regression achieved better validation performance across all reported metrics.

Based on these results, Logistic Regression was selected for the final test evaluation.

## Final Test Results

The selected Logistic Regression model was evaluated on the held-out test set.

| Metric | Result |
|---|---:|
| Accuracy | 89.34% |
| Precision | 88.39% |
| Recall | 90.58% |
| F1 Score | 89.47% |
| ROC-AUC | 96.03% |

### Confusion Matrix

```text
                 Predicted
                 Negative  Positive

Actual Negative     4405       595
Actual Positive      471      4529
```

The model correctly classified 8,934 out of 10,000 reviews.

## Evaluation Metrics

The following metrics were used to assess model performance:

- **Accuracy:** The proportion of all predictions that were correct.
- **Precision:** How many reviews predicted as positive were actually positive.
- **Recall:** How many actual positive reviews the model successfully identified.
- **F1 Score:** The harmonic mean of precision and recall.
- **ROC-AUC:** Measures how effectively the model distinguishes between positive and negative reviews across classification thresholds.

## Key Findings

- Logistic Regression outperformed the LSTM on the validation set.
- The traditional TF-IDF approach achieved strong performance without requiring a neural network.
- The final Logistic Regression model achieved 89.34% test accuracy and a 96.03% ROC-AUC.
- The comparison demonstrated that a more complex neural architecture does not necessarily produce better results for every NLP task.

## Technologies Used

- Python
- Pandas
- NumPy
- spaCy
- Scikit-learn
- PyTorch
- Matplotlib
- Joblib

## Limitations

- The classifier is limited to binary sentiment classification.
- Sarcasm, ambiguous language, and context-dependent expressions may be difficult to classify correctly.
- The models were evaluated on the available IMDB review dataset, so performance on reviews from other domains has not been established.
- The project focuses on model development and evaluation rather than deployment.

## Future Improvements

Potential extensions include:

- Logistic Regression feature explainability using model coefficients.
- Further LSTM experimentation.
- Error analysis of incorrectly classified reviews.
- A simple inference API for testing new reviews.

These are potential extensions rather than requirements for the completed baseline comparison.

## Conclusion

This project provided an opportunity to explore the NLP pipeline, from text preprocessing and feature extraction to model training and evaluation.

Comparing Logistic Regression with an LSTM demonstrated the importance of evaluating different approaches rather than assuming that a more complex architecture will always perform better.
