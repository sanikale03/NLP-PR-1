# app.py — Airline Tweet Sentiment Analyzer
# Red & White Skill Education | NLP PR 1
# Run: streamlit run app.py

import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Airline Tweet Sentiment Analyzer',
    page_icon='✈️',
    layout='centered'
)

# ── NLTK Resource Download (silent, at startup) ───────────────────────────────
import nltk
for resource in ['stopwords', 'punkt', 'punkt_tab', 'vader_lexicon',
                 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng']:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

# ── Import shared utilities ───────────────────────────────────────────────────
from nlp_utils import (clean_text, heuristic_sentiment,
                       vader_sentiment, tokenize)

# ── Load ML Model (cached) ────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        return joblib.load('sentiment_model.joblib')
    except FileNotFoundError:
        return None

model = load_model()

# ── Helper: colour-coded result ───────────────────────────────────────────────
LABEL_EMOJI = {'positive': '😊', 'neutral': '😐', 'negative': '😡'}
LABEL_COLOR = {'positive': 'success', 'neutral': 'warning', 'negative': 'error'}

def show_result(label: str):
    emoji = LABEL_EMOJI.get(label, '')
    if label == 'positive':
        st.success(f'{emoji} **Positive** — This tweet expresses a positive sentiment.')
    elif label == 'negative':
        st.error(f'{emoji} **Negative** — This tweet expresses a negative sentiment.')
    else:
        st.warning(f'{emoji} **Neutral** — This tweet does not express strong sentiment.')

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title('ℹ️ About')
    st.markdown("""
**Project:** NLP PR 1 — Airline Tweet Sentiment Analyzer  
**Institute:** Red & White Skill Education  
**Dataset:** [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)  
~14,640 real tweets labelled **negative / neutral / positive**.

---
**Three Approaches:**
- 🔧 **Heuristic** — Rule-based lexicon with negation handling  
- 🤖 **VADER** — API-based (SentimentIntensityAnalyzer)  
- 🧠 **ML Model** — TF-IDF (1,2-grams) + Logistic Regression

---
**Topics:** NLP Pipeline · RegEx · BoW · TF-IDF · N-grams · Word2Vec · POS Tagging · Streamlit
    """)

# ── Title ─────────────────────────────────────────────────────────────────────
st.title('✈️ Airline Tweet Sentiment Analyzer')
st.markdown('*From raw tweets to a deployed NLP app — NLP PR 1*')
st.divider()

# ── Example Tweet Buttons ─────────────────────────────────────────────────────
st.markdown('**📌 Try an example tweet:**')
col1, col2, col3 = st.columns(3)

example_tweets = {
    '😊 Positive': 'Thank you @SouthwestAir for the amazing crew and smooth flight! Best experience ever.',
    '😡 Negative': '@united your baggage handling is terrible. 3 hour delay and my luggage is lost. Never again!',
    '😑 Neutral':  '@AmericanAir flight AA100 is on time. No issues so far.',
}

if 'tweet_input' not in st.session_state:
    st.session_state['tweet_input'] = ''

for col, (label, text) in zip([col1, col2, col3], example_tweets.items()):
    with col:
        if st.button(label, use_container_width=True):
            st.session_state['tweet_input'] = text

# ── Text Input ────────────────────────────────────────────────────────────────
tweet_input = st.text_area(
    '✍️ Enter a tweet (or paste one):',
    value=st.session_state['tweet_input'],
    height=100,
    max_chars=500,
    placeholder='Type or paste an airline tweet here…'
)

# ── Approach Selector ────────────────────────────────────────────────────────
approach = st.radio(
    '🔬 Choose approach:',
    ['🧠 ML Model (TF-IDF + Logistic Regression)',
     '🔧 Heuristic (Rule-based Lexicon)',
     '🤖 VADER (API-based)'],
    horizontal=True
)

# ── Predict Button ────────────────────────────────────────────────────────────
predict_clicked = st.button('🔍 Predict Sentiment', type='primary', use_container_width=True)

if predict_clicked:
    # ── Input validation ──────────────────────────────────────────────────────
    raw_text = tweet_input.strip()

    if not raw_text:
        st.warning('⚠️ Please enter a tweet before clicking Predict.')
        st.stop()

    # Truncate if too long
    if len(raw_text) > 500:
        raw_text = raw_text[:500]
        st.info('ℹ️ Input truncated to 500 characters.')

    cleaned = clean_text(raw_text)

    if not cleaned:
        st.warning('⚠️ After cleaning, the input is empty (only URLs, mentions, or symbols). Try a different tweet.')
        st.stop()

    st.divider()
    st.markdown(f'**🔄 Cleaned text:** `{cleaned}`')

    # ── Run selected approach ─────────────────────────────────────────────────
    if '🧠 ML Model' in approach:
        if model is None:
            st.error('❌ Model file not found. Run the notebook (Task 6.7) first to generate `sentiment_model.joblib`.')
            st.stop()
        label = model.predict([cleaned])[0]
        proba = model.predict_proba([cleaned])[0]
        classes = model.classes_

        show_result(label)

        # Probability bar chart
        st.markdown('**📊 Class Probabilities:**')
        prob_df = pd.DataFrame({'Sentiment': classes, 'Probability': proba})
        st.bar_chart(prob_df.set_index('Sentiment'))

    elif '🔧 Heuristic' in approach:
        label = heuristic_sentiment(cleaned)
        show_result(label)
        st.caption('Rule-based approach: counts positive/negative words, flips polarity on negation.')

    else:  # VADER
        label = vader_sentiment(raw_text)   # VADER works best on raw text
        show_result(label)
        st.caption('VADER uses a pre-built social-media lexicon and compound score threshold ±0.05.')

    # ── POS Expander ──────────────────────────────────────────────────────────
    with st.expander('🔤 View POS Tags of this tweet'):
        try:
            tokens = nltk.word_tokenize(cleaned)
            tagged = nltk.pos_tag(tokens)
            pos_df = pd.DataFrame(tagged, columns=['Token', 'POS Tag'])

            tag_desc = {
                'NN': 'Noun', 'NNS': 'Noun plural', 'NNP': 'Proper noun',
                'VB': 'Verb', 'VBD': 'Verb past', 'VBG': 'Verb gerund',
                'VBN': 'Verb past participle', 'VBP': 'Verb present', 'VBZ': 'Verb 3rd person',
                'JJ': 'Adjective', 'JJR': 'Adj comparative', 'JJS': 'Adj superlative',
                'RB': 'Adverb', 'RBR': 'Adv comparative', 'RBS': 'Adv superlative',
                'PRP': 'Pronoun', 'IN': 'Preposition', 'DT': 'Determiner',
                'CC': 'Conjunction', 'CD': 'Cardinal number',
            }
            pos_df['Description'] = pos_df['POS Tag'].map(lambda t: tag_desc.get(t, t))
            st.dataframe(pos_df, use_container_width=True)
        except Exception as e:
            st.error(f'POS tagging failed: {e}')

st.divider()
st.caption('© 2026 Red & White Skill Education · NLP PR 1 · Airline Tweet Sentiment Analyzer')

