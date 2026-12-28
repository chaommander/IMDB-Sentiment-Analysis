# IMDb Sentiment Analysis

A machine learning project comparing a TF-IDF + Logistic Regression
classifier with a PyTorch LSTM for binary sentiment classification
of IMDb movie reviews.

The objective was to build, train, and evaluate both approaches,
then compare their performance on unseen validation data.

## Dataset

The project uses the IMDb Dataset of 50K Movie Reviews, containing
50,000 movie reviews labeled as either positive or negative.

The dataset is not included in this repository.

Place `IMDB_Dataset.csv` inside the `data/` directory before
running the notebook.

## Project Pipeline

### 1. Preprocessing

- Removed HTML tags from reviews.
- Converted text to lowercase.
- Tokenized reviews using spaCy.
- Removed stop words.
- Cached tokenized reviews using Joblib to avoid repeating
  the expensive tokenization process.

### 2. Data Splitting

The dataset was divided into three stratified subsets:

| Split | Samples | Percentage |
|---|---:|---:|
| Training | 32,000 | 64% |
| Validation | 8,000 | 16% |
| Testing | 10,000 | 20% |

The validation set was used to compare the models.
The test set was reserved for the final evaluation.

### 3. Models

**TF-IDF + Logistic Regression**

- TF-IDF feature extraction
- `min_df=5`
- Logistic Regression with `max_iter=1000`

**LSTM**

- Vocabulary constructed from training data
- Embedding dimension: 250
- LSTM hidden dimension: 128
- Two output classes
- Trained for five epochs using PyTorch

## Results

### Validation Comparison

Both models were evaluated on the same validation set.

| Metric | Logistic Regression | LSTM |
|---|---:|---:|
| Accuracy | 88.91% | 85.84% |
| Precision | 87.32% | 84.43% |
| Recall | 91.05% | 87.88% |
| F1 Score | 89.14% | 86.12% |
| ROC-AUC | 95.79% | 92.72% |

Logistic Regression outperformed the LSTM across all five
validation metrics.

Based on these results, Logistic Regression was selected
for final testing.

### Final Test Results — Logistic Regression

| Metric | Score |
|---|---:|
| Accuracy | 89.34% |
| Precision | 88.39% |
| Recall | 90.58% |
| F1 Score | 89.47% |
| ROC-AUC | 96.03% |

**Confusion Matrix**

Rows represent actual labels; columns represent predicted labels.

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 4,405 | 595 |
| Actual Positive | 471 | 4,529 |

The model correctly classified 8,934 out of 10,000 test reviews.

## Error Analysis

A small sample of false positives and false negatives from
the validation set was inspected for both models.

Several recurring patterns were observed:

- Mixed positive and negative sentiment within the same review.
- Strong sentiment words that did not represent the overall
  opinion of the review.
- Long reviews containing multiple arguments or changes in tone.
- Sarcasm and irony.
- Sentiment words referring to something other than the movie itself.

These observations come from a limited sample of misclassified
reviews and should not be interpreted as statistically established
causes of model errors.

## Limitations

- The task is limited to binary sentiment classification.
- Sarcasm, irony, and mixed sentiment can be difficult to classify.
- Removing stop words can remove important negation terms such
  as "not", potentially weakening sentiment-related information.
- Performance on reviews from other domains has not been evaluated.
- The project is an experimental learning project and is not
  intended as a deployed application.

## Technologies

- Python
- Pandas
- NumPy
- spaCy
- Scikit-learn
- PyTorch
- Matplotlib
- Joblib

## Future Improvements

- Investigate the effect of preserving negation during preprocessing.
- Explore n-gram configurations for TF-IDF.
- Examine Logistic Regression feature importance.
- Experiment with additional neural architectures.

## Reproducibility

The notebook and dependency information are provided in this
repository.

The dataset must be obtained separately and placed in the
`data/` directory before execution.

See the repository setup instructions for the required environment
and execution steps.

## Project Structure

```text
sentiment-analysis/
├── data/
│   └── IMDB_Dataset.csv
├── notebooks/
│   └── sentiment_analysis.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```
## Setup

Install the dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
pip install jupyter
```

### Running the Notebook

From the project root, navigate to the `notebooks` directory:

```bash
cd notebooks
jupyter notebook
```

Open `sentiment_analysis.ipynb` and run the cells from top to bottom.
