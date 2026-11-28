# nlp_utils.py
# Shared utility functions used by both NLP_PR1.ipynb and app.py
# Red & White Skill Education — NLP PR 1

import re
import nltk

# ── NLTK downloads (silent) ──────────────────────────────────────────────────
for resource in ['stopwords', 'punkt', 'punkt_tab', 'vader_lexicon',
                 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng']:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# ── Stop-words: keep negation words ─────────────────────────────────────────
NEGATION_WORDS = {'no', 'not', 'nor', 'never', 'neither', 'nobody',
                  'nothing', 'nowhere', "n't", "won't", "can't", "don't",
                  "isn't", "wasn't", "aren't", "weren't", "hasn't",
                  "haven't", "hadn't", "wouldn't", "couldn't", "shouldn't"}

_base_stopwords = set(stopwords.words('english'))
STOP_WORDS = _base_stopwords - NEGATION_WORDS  # negation words kept!


# ── Text Cleaning ─────────────────────────────────────────────────────────────
def clean_text(s: str) -> str:
    """
    Apply all RegEx cleaning rules in correct order:
    1. Lowercase
    2. Remove URLs
    3. Remove @mentions
    4. Handle hashtags  → keep the word, drop the '#'
    5. Remove numbers
    6. Remove punctuation / non-alpha characters
    7. Collapse extra whitespace
    """
    if not isinstance(s, str):
        return ""
    s = s.lower()                                   # 1. lowercase
    s = re.sub(r'https?://\S+|www\.\S+', '', s)     # 2. URLs
    s = re.sub(r'@\w+', '', s)                      # 3. @mentions
    s = re.sub(r'#(\w+)', r'\1', s)                 # 4. hashtags → word
    s = re.sub(r'\d+', '', s)                        # 5. numbers
    s = re.sub(r'[^a-z\s]', '', s)                  # 6. punctuation / symbols
    s = re.sub(r'\s+', ' ', s).strip()              # 7. extra whitespace
    return s


# ── Tokenisation ──────────────────────────────────────────────────────────────
def tokenize(text: str) -> list:
    """Tokenise cleaned text and remove stop-words (keeping negation words)."""
    try:
        tokens = nltk.word_tokenize(text)
    except Exception:
        tokens = text.split()
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


# ── Heuristic Sentiment Lexicon ───────────────────────────────────────────────
# Words chosen by studying airline-tweet vocabulary
POSITIVE_WORDS = {
    'thanks', 'thank', 'great', 'good', 'excellent', 'amazing', 'wonderful',
    'fantastic', 'love', 'loved', 'helpful', 'friendly', 'nice', 'best',
    'happy', 'pleased', 'satisfied', 'awesome', 'perfect', 'smooth',
    'quick', 'fast', 'professional', 'kind', 'appreciate', 'appreciated',
    'impressed', 'comfortable', 'clean', 'prompt', 'timely', 'safe',
    'enjoyable', 'pleasant', 'delightful', 'superb', 'outstanding'
}

NEGATIVE_WORDS = {
    'delay', 'delayed', 'late', 'lost', 'rude', 'cancelled', 'cancel',
    'terrible', 'horrible', 'worst', 'awful', 'bad', 'poor', 'angry',
    'disappointed', 'frustrating', 'frustrated', 'disgusting', 'disgusted',
    'unhappy', 'upset', 'problem', 'problems', 'issue', 'issues',
    'broken', 'missing', 'waited', 'waiting', 'complaint', 'complain',
    'unacceptable', 'unprofessional', 'negligent', 'pathetic', 'ridiculous',
    'stranded', 'overbooked', 'rerouted', 'damaged', 'compensation',
    'hours', 'inconvenient', 'mislead', 'lied'
}

NEGATION_TRIGGER = {'not', 'no', 'never', 'nor', "n't", 'neither', 'nobody'}


def heuristic_sentiment(text: str) -> str:
    """
    Count positive and negative words, flipping polarity when preceded
    by a negation word within a 2-word window.
    Returns 'positive', 'negative', or 'neutral'.
    """
    tokens = text.lower().split()
    pos_score = 0
    neg_score = 0

    for i, token in enumerate(tokens):
        # Check if any of the previous 2 words is a negation trigger
        window = tokens[max(0, i - 2):i]
        negated = any(w in NEGATION_TRIGGER for w in window)

        if token in POSITIVE_WORDS:
            if negated:
                neg_score += 1   # "not great" → negative
            else:
                pos_score += 1
        elif token in NEGATIVE_WORDS:
            if negated:
                pos_score += 1   # "not bad" → positive
            else:
                neg_score += 1

    if pos_score > neg_score:
        return 'positive'
    elif neg_score > pos_score:
        return 'negative'
    else:
        return 'neutral'


# ── VADER API-based Sentiment ─────────────────────────────────────────────────
_vader = None

def get_vader():
    global _vader
    if _vader is None:
        _vader = SentimentIntensityAnalyzer()
    return _vader


def vader_sentiment(text: str) -> str:
    """VADER compound score: ≥0.05 → positive, ≤-0.05 → negative, else neutral."""
    sia = get_vader()
    compound = sia.polarity_scores(text)['compound']
    if compound >= 0.05:
        return 'positive'
    elif compound <= -0.05:
        return 'negative'
    else:
        return 'neutral'

