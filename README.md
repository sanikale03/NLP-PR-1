# ✈️ NLP PR-1 — Airline Tweet Sentiment Analyzer

## 📌 Project Overview

This practical builds an Airline Tweet Sentiment Analyzer using Natural Language Processing (NLP), machine-learning techniques and a Streamlit application. It follows the journey from raw airline tweets through text cleaning, exploratory data analysis, feature extraction, model comparison and deployment.

| Field | Detail |
|---|---|
| **Student** | **Sanika Kale** |
| **Institute** | Red & White Skill Education |
| **Subject** | Natural Language Processing (NLP) |
| **Project** | Practical Report 1 (PR 1) |
| **Task** | Airline Tweet Sentiment Analyzer — from raw tweets to a deployed Streamlit app |
| **Dataset** | [Twitter US Airline Sentiment — Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) |
| **Total Marks** | 10 |

**Important:** The performance values below are the results supplied in the project report. Re-run the notebook to reproduce them in your own environment. The dataset file `Tweets.csv` is not included and must be downloaded separately.

------
## 📺 Presentation Video

👉 **https://drive.google.com/file/d/1kmwR3SfuSy2SD7GK4B7VeyXmdcdiLr2x/view?usp=sharing**
------------------------------------------------------------------------

## 🎯 Objectives

- Understand NLP fundamentals and the end-to-end text-processing pipeline.
- Explore airline tweets and identify sentiment patterns.
- Clean raw tweets using regular expressions.
- Tokenize text and remove stop words while retaining negation words.
- Compare heuristic and VADER sentiment approaches.
- Extract text features using Bag-of-Words, TF-IDF, n-grams and Word2Vec.
- Train and evaluate Naive Bayes and Logistic Regression classifiers.
- Compare model performance using accuracy and Macro-F1.
- Explore POS tagging and POS-filtered features.
- Deploy the sentiment analyzer using Streamlit.

---

## 📂 Project Inputs — Dataset

The project uses the **Twitter US Airline Sentiment** dataset from Kaggle. It contains tweets about US airlines with sentiment labels and airline names.

The notebook uses these important columns:

| Column | Description |
|---|---|
| `text` | Original tweet text |
| `airline_sentiment` | Sentiment label: negative, neutral or positive |
| `airline` | Airline mentioned in the tweet |

Download `Tweets.csv` from Kaggle and place it in the project folder before running the notebook. The notebook and Streamlit app require the dataset/model files described below.

---

## 🧠 NLP Concepts Covered

### 1. Text Cleaning

Regular expressions are used to lowercase text, remove URLs and mentions, and handle hashtags and other tweet-specific noise.

### 2. Tokenization and Stop-word Removal

Tweets are split into tokens and common stop words are removed. Negation words are retained because words such as “not” can change the meaning and sentiment of a sentence.

### 3. Heuristic and VADER Sentiment

A rule-based heuristic and VADER sentiment analyzer are used as baseline approaches before training supervised machine-learning models.

### 4. Bag-of-Words and TF-IDF

Bag-of-Words represents text using token counts. TF-IDF weights terms according to their importance in the document collection. Unigrams and bigrams are compared.

### 5. Word2Vec Embeddings

Word2Vec learns dense word representations. The practical covers CBoW and Skip-gram concepts and uses averaged word vectors for classification and PCA visualisation.

### 6. Classification and Evaluation

Multinomial Naive Bayes and Logistic Regression are evaluated using accuracy and Macro-F1. Stratified cross-validation and error analysis are also included.

### 7. POS Tagging

Part-of-speech tags are inspected and POS-filtered TF-IDF features are compared with full-text features.

### 8. Streamlit Deployment

A Streamlit interface accepts tweet text, predicts sentiment and presents the selected approach's output.

---

## 🚀 Project Workflow

```text
Start
  ↓
Install Dependencies and Set Up NLTK
  ↓
Task 1 — Load Dataset, NLP Fundamentals and EDA
  ↓
Task 2 — Text Cleaning, Tokenization and Stop-word Removal
  ↓
Task 3 — Heuristic and VADER Sentiment Analysis
  ↓
Task 4 — Bag-of-Words, TF-IDF and N-gram Features
  ↓
Task 5 — Word2Vec Embeddings and PCA Visualisation
  ↓
Task 6 — Model Training, Cross-validation and Evaluation
  ↓
Task 7 — POS Tagging and POS-filtered Features
  ↓
Task 8 — Streamlit Application and Deployment
  ↓
Save Model, Graphs and Notebook Outputs
  ↓
Export Notebook to HTML and Prepare Submission
```

---

## 🧪 Practical Tasks — Task 1 to Task 8

### Task 1 — NLP Fundamentals, Dataset and EDA

Loads and inspects the airline tweet dataset, checks missing values and duplicates, reviews sample tweets, and explores sentiment distribution, airline distribution and tweet characteristics.

**Expected outputs:** Dataset shape, sample records, null and duplicate counts, class distribution and EDA plots.

### Task 2 — Text Cleaning and Preprocessing

Cleans tweets using regular expressions, tokenizes the text and removes stop words while keeping negation words that can affect sentiment.

**Expected outputs:** Original and cleaned tweet examples, token examples and processed text for later feature extraction.

### Task 3 — Heuristic and VADER Sentiment Analysis

Creates baseline predictions using a heuristic lexicon and VADER's `SentimentIntensityAnalyzer`, then compares their performance against the labelled dataset.

**Expected outputs:** Baseline sentiment predictions, classification metrics and comparison results.

### Task 4 — Bag-of-Words, TF-IDF and N-grams

Builds Bag-of-Words and TF-IDF representations, compares unigram and bigram features, and trains classification models using the extracted features.

**Expected outputs:** Feature-size analysis, model scores, top-word plots and Macro-F1 comparison.

### Task 5 — Word Embeddings and Word2Vec

Introduces CBoW and Skip-gram Word2Vec models, creates averaged word vectors and visualises the embeddings using PCA.

**Expected outputs:** Word2Vec vectors, embedding visualisation and classification results.

### Task 6 — Classification Pipeline and Evaluation

Trains and compares Multinomial Naive Bayes and Logistic Regression models. It also includes stratified cross-validation and error analysis.

**Expected outputs:** Accuracy, Macro-F1, cross-validation results, confusion matrix and model comparison plots. The best pipeline is saved as `sentiment_model.joblib` for the app.

### Task 7 — POS Tagging and POS-filtered Features

Uses NLTK part-of-speech tagging to inspect word categories and compare POS-filtered TF-IDF features with full-text features.

**Expected outputs:** POS tag examples, POS distribution chart and POS-filtered model comparison.

### Task 8 — Streamlit Application and Deployment

Uses `app.py` and `nlp_utils.py` to provide a tweet sentiment prediction interface. The app can use the trained model and the supported baseline approaches.

**Expected outputs:** Streamlit app, example predictions, cleaned-text display and model probability visualisation where available.

---

## 📊 Results Comparison

The following results are the values provided in the project report:

| Approach | Features | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Heuristic | Rule-based lexicon | 0.4851 | 0.5096 |
| VADER | `SentimentIntensityAnalyzer` | 0.5489 | 0.5146 |
| BoW | `CountVectorizer` + `MultinomialNB` | 0.7769 | 0.6995 |
| BoW | `CountVectorizer` + `LogisticRegression` | 0.7595 | 0.7182 |
| TF-IDF (1,1) | Unigrams + `LogisticRegression` | 0.7713 | 0.7291 |
| **TF-IDF (1,2)** | **Unigrams + bigrams + Logistic Regression** | **0.7838** | **0.7428** |
| Word2Vec | Averaged vectors + `LogisticRegression` | 0.7197 | 0.6662 |

- **5-Fold Stratified CV Macro-F1 (Train):** `0.7264 ± 0.0088`
- **Test Macro-F1:** `0.7428`
- **Train–test gap:** `0.0164`
- **POS-filtered TF-IDF (1,2) Macro-F1:** `0.6325` (difference: `-0.1103` versus full-text)

**Best reported approach:** TF-IDF with unigrams and bigrams using Logistic Regression, with Macro-F1 of `0.7428`.

---

## 📈 Graphs and Outputs

The project report refers to the following screenshots and plots. Keep the image files in the `screenshots/` folder using these filenames so the images display correctly in GitHub:

| Screenshot / Graph | Description |
|---|---|
| `screenshots/app_start.png` | Streamlit app start screen with example buttons and approach selector |
| `screenshots/app_positive.png` | Positive sentiment prediction |
| `screenshots/app_negative.png` | Negative sentiment prediction |
| `screenshots/app_prob_chart.png` | Class-probability chart for the ML model |
| `screenshots/app_pos_expander.png` | POS tagging table in the Streamlit app |
| `screenshots/eda_plots.png` | EDA: class distribution, sentiment by airline and tweet length |
| `screenshots/top_words.png` | Top tokens for negative and positive classes |
| `screenshots/feature_size.png` | Feature-size analysis |
| `screenshots/word2vec_pca.png` | PCA visualisation of Word2Vec embeddings |
| `screenshots/pos_distribution.png` | POS-tag proportions by sentiment class |
| `screenshots/f1_comparison.png` | Macro-F1 comparison across approaches |
| `screenshots/cm_baseline.png` | Baseline confusion matrix |

**Note:** These are image references, not embedded image data. Add the actual graph files to `screenshots/` after generating or exporting them from the notebook/app.

---

## 📁 Project Folder Structure

```text
NLP_PR1_Sanika_Kale/
│
├── NLP_PR1.ipynb
├── NLP_PR1.html
├── app.py
├── nlp_utils.py
├── sentiment_model.joblib
├── requirements.txt
├── README.md
└── screenshots/
    ├── app_start.png
    ├── app_positive.png
    ├── app_negative.png
    ├── app_prob_chart.png
    ├── app_pos_expander.png
    ├── eda_plots.png
    ├── top_words.png
    ├── feature_size.png
    ├── word2vec_pca.png
    ├── pos_distribution.png
    ├── f1_comparison.png
    └── cm_baseline.png
```

The dataset `Tweets.csv` is not included in the repository. Download it from Kaggle and place it in the project folder. The trained model file is generated by running the notebook's model-saving step.

---

## 🛠️ Technologies Used

- **Python** — project implementation.
- **Pandas and NumPy** — data handling and numerical operations.
- **NLTK** — tokenization, stop words, VADER and POS tagging.
- **Regular Expressions (`re`)** — tweet cleaning.
- **Scikit-learn** — vectorizers, machine-learning models and evaluation.
- **Gensim** — Word2Vec embeddings.
- **Matplotlib and Seaborn** — plots and visualisations.
- **Joblib** — saving and loading the trained model.
- **Streamlit** — interactive web application.
- **Jupyter Notebook** — practical implementation and analysis.

---

## 📦 Installation and How to Run

### 1. Open the project folder

Open a terminal in the project directory.

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `python` is not recognised on Windows, try:

```bash
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

### 3. Download the dataset

Download `Tweets.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) and place it in the same project folder as the notebook.

### 4. Run the notebook

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `NLP_PR1.ipynb` and run the cells from top to bottom. This performs the analysis and generates the saved model when the relevant notebook cell is executed.

### 5. Launch the Streamlit app

```bash
streamlit run app.py
```

The app requires the files and model expected by `app.py`. If the model file has not yet been generated, run the notebook's model-training and save steps first.

---

## 📦 Requirements

Install the packages listed in `requirements.txt`. The project uses the following libraries:

```text
numpy
pandas
matplotlib
seaborn
nltk
scikit-learn
gensim
joblib
streamlit
```

For reproducibility, use the package versions specified in the project's `requirements.txt`. The project report specifies scikit-learn `1.4.2` for the saved `sentiment_model.joblib`; keep the training and deployment versions compatible.

---

## 🎓 Key Learning Points

1. Text cleaning is important for social-media text; removing mentions and URLs helps reduce noise.
2. Negation words should be retained because they can reverse the meaning of a tweet.
3. TF-IDF with bigrams achieved the strongest reported Macro-F1 among the compared approaches.
4. VADER provides a useful unsupervised baseline for social-media sentiment, while supervised models performed better in the reported comparison.
5. Word2Vec provides dense word representations but did not outperform TF-IDF in the reported experiment.
6. POS tagging provides another way to inspect the language used across sentiment classes.
7. A saved machine-learning pipeline can be integrated into a Streamlit application for interactive predictions.

---

## 👩‍💻 Author

**Sanika Kale**  
MCA Student | AI/ML & Data Science  
Red & White Skill Education

---


