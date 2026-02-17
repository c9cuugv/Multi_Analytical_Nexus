import os
import pickle
import numpy as np
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from src.utils import stemming, preprocess_text, stop_words

# Initialize paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')

# Global cache for models
_models = {}

def get_model(key):
    """
    Lazy loader for models and vectorizers.
    key: 'sentiment' or 'spam'
    """
    if key not in _models:
        model_path = os.path.join(MODELS_DIR, f'{key}_model.pkl')
        vect_path = os.path.join(MODELS_DIR, f'{key}_vectorizer.pkl')

        if not os.path.exists(model_path) or not os.path.exists(vect_path):
            raise FileNotFoundError(f"Model or vectorizer for {key} not found at {MODELS_DIR}")

        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            with open(vect_path, 'rb') as f:
                vectorizer = pickle.load(f)
            _models[key] = (model, vectorizer)
        except Exception as e:
            raise Exception(f"Failed to load {key} model: {str(e)}")

    return _models[key]

# --- Sentiment Analysis ---
def analyze_sentiment(text):
    if not text:
        return "Please enter text."

    try:
        model, vectorizer = get_model('sentiment')
    except Exception as e:
        return f"Error: {str(e)}"

    # Preprocess using the same logic as training
    processed_text = stemming(text)
    
    # Vectorize
    input_feature = vectorizer.transform([processed_text])
    
    # Predict probabilities
    # Classes are expected to be [0, 1] where 0=Negative, 1=Positive
    prediction = model.predict_proba(input_feature)[0]
    
    prob_neg = prediction[0]
    prob_pos = prediction[1]
    
    # Logic to include Neutral
    # If confidence is low (difference between pos and neg is small)
    if abs(prob_pos - prob_neg) < 0.1: # Threshold can be adjusted
        return "Neutral 😐"
    elif prob_pos > prob_neg:
        return "Positive 🤗"
    else:
        return "Negative 😤😔"

# --- Spam Detection ---
def check_spam(text):
    if not text:
        return "Please enter text."

    try:
        model, vectorizer = get_model('spam')
    except Exception as e:
        return f"Error: {str(e)}"

    # Vectorize (Spam model trained on raw text, handled by TFIDF)
    input_feature = vectorizer.transform([text])

    # Predict
    prediction = model.predict(input_feature)

    # Training mapping: spam=0, ham=1
    # Logic: return "Not spam" if 1, "Spam" if 0
    if prediction[0] == 1:
        return "Not spam"
    else:
        return "Spam"

# --- Summarization Helpers ---
def get_sentences(text):
    """Use NLTK's sentence tokenizer for accurate sentence splitting."""
    text = preprocess_text(text)
    try:
        sentences = nltk.sent_tokenize(text)
    except:
        # Fallback to simple splitting if tokenizer fails
        sentences = re.split(r'(?<=[.!?])\s+', text)
    
    # Clean up sentences
    cleaned_sentences = []
    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) > 10:  # Filter out very short fragments
            cleaned_sentences.append(sentence)
    
    return cleaned_sentences

def calculate_sentence_scores(sentences):
    """Calculate importance scores for each sentence using TF-IDF."""
    if len(sentences) == 0:
        return {}
    
    # Use TF-IDF to get sentence importance
    try:
        # Use local TfidfVectorizer for summarization (scoring within the document)
        vectorizer = TfidfVectorizer(stop_words='english', min_df=1)
        tfidf_matrix = vectorizer.fit_transform(sentences)
        
        # Calculate sentence scores based on average TF-IDF values
        sentence_scores = {}
        for idx in range(len(sentences)):
            # Get the TF-IDF scores for this sentence
            sentence_vector = tfidf_matrix[idx].toarray().flatten()
            # Score is the sum of TF-IDF values (higher = more important words)
            sentence_scores[idx] = np.sum(sentence_vector)
    except:
        # Fallback: simple word count based scoring
        sentence_scores = {idx: len(s.split()) for idx, s in enumerate(sentences)}
    
    return sentence_scores

def apply_position_weighting(sentence_scores, num_sentences):
    """Apply position-based weighting - first and last sentences are often important."""
    weighted_scores = {}
    for idx, score in sentence_scores.items():
        position_weight = 1.0
        # Boost first few sentences (often contain key information)
        if idx < 2:
            position_weight = 1.3
        # Boost last sentence (often contains conclusion)
        elif idx == num_sentences - 1:
            position_weight = 1.2
        # Slight boost to early-middle sentences
        elif idx < num_sentences * 0.3:
            position_weight = 1.1
        
        weighted_scores[idx] = score * position_weight
    
    return weighted_scores

# --- Summarization ---
def generate_summary(text, ratio=0.3, min_sentences=1, max_sentences=5):
    """
    Generate a coherent summary of the input text.
    """
    # Handle empty or very short input
    if not text or len(text.strip()) < 50:
        return text.strip() if text else "Please provide text to summarize."
    
    # Get sentences using proper tokenization
    sentences = get_sentences(text)
    
    # If very few sentences, return as-is
    if len(sentences) <= min_sentences:
        return text.strip()
    
    # Calculate how many sentences to include
    num_summary_sentences = max(min_sentences, min(max_sentences, int(len(sentences) * ratio)))
    
    # If we're keeping most sentences anyway, just return all
    if num_summary_sentences >= len(sentences):
        return text.strip()
    
    # Calculate sentence importance scores
    sentence_scores = calculate_sentence_scores(sentences)
    
    # Apply position-based weighting
    weighted_scores = apply_position_weighting(sentence_scores, len(sentences))
    
    # Get top-scoring sentence indices
    ranked_indices = sorted(weighted_scores.keys(), key=lambda x: weighted_scores[x], reverse=True)
    top_indices = sorted(ranked_indices[:num_summary_sentences])  # Sort by original position
    
    # Build summary maintaining original sentence order
    summary_sentences = [sentences[idx] for idx in top_indices]
    
    # Join sentences with proper spacing
    summary = ' '.join(summary_sentences)
    
    # Clean up the final summary
    summary = re.sub(r'\s+', ' ', summary).strip()
    
    # Ensure summary ends with proper punctuation
    if summary and summary[-1] not in '.!?':
        summary += '.'
    
    return summary
