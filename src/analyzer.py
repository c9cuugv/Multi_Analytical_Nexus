import os
import pickle
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from nltk.cluster.util import cosine_distance
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Initialize paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')

# Download required nltk data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

port_stem = PorterStemmer()
stop_words = stopwords.words('english')

def stemming(content):
    stemmed_con = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_con = stemmed_con.lower()
    stemmed_con = stemmed_con.split()
    stemmed_con = [port_stem.stem(word) for word in stemmed_con if word not in stop_words]
    return ' '.join(stemmed_con)

# --- Sentiment Analysis ---
def analyze_sentiment(text):
    model_path = os.path.join(MODELS_DIR, 'trained_model.sav')
    data_path = os.path.join(DATA_DIR, 'output (2).csv')
    
    if not os.path.exists(model_path):
        return "Error: Sentiment model not found."

    # Load data
    column_names = ['target', 'id', 'date', 'flag', 'user', 'text']
    df = pd.read_csv(data_path, names=column_names, encoding='ISO-8859-1')
    df['stemmed_content'] = df['text'].apply(stemming)
    
    new_df = df.where((pd.notnull(df)), '')
    X = new_df['stemmed_content']
    Y = new_df['target']
    
    # Replicate the exact train_test_split from original code
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=3)
    y_train = y_train.astype('int')

    loaded_model = pickle.load(open(model_path, 'rb'))
    
    input_data = [stemming(text)]
    
    # The original code DOES THIS:
    combined_data = pd.concat([x_train, pd.Series(input_data)])
    
    feature_ext = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
    x_combined_feature = feature_ext.fit_transform(combined_data)
    
    # Retrain (as in original)
    loaded_model.fit(x_combined_feature, pd.concat([y_train, pd.Series([0])])) # Dummy Y for input
    
    input_data_feature = feature_ext.transform(input_data)
    prediction = loaded_model.predict_proba(input_data_feature)
    
    if prediction[0][1] > prediction[0][0]:
        return "Negative 😤😔"
    elif prediction[0][0] == prediction[0][1]:
        return "Neutral 😐"
    else:
        return "Positive 🤗"

# --- Summarization ---
# Download additional nltk data for better sentence tokenization
nltk.download('punkt_tab', quiet=True)

def preprocess_text(text):
    """Clean and normalize text for better processing."""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Ensure proper spacing after punctuation
    text = re.sub(r'([.!?])([A-Z])', r'\1 \2', text)
    return text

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

def calculate_sentence_scores(sentences, stop_words):
    """Calculate importance scores for each sentence using TF-IDF."""
    if len(sentences) == 0:
        return {}
    
    # Use TF-IDF to get sentence importance
    try:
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

def generate_summary(text, ratio=0.3, min_sentences=1, max_sentences=5):
    """
    Generate a coherent summary of the input text.
    
    Args:
        text: Input text to summarize
        ratio: Fraction of sentences to include (default 0.3 = 30%)
        min_sentences: Minimum number of sentences in summary
        max_sentences: Maximum number of sentences in summary
    
    Returns:
        A coherent summary maintaining sentence order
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
    sentence_scores = calculate_sentence_scores(sentences, stop_words)
    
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

# --- Spam Detection ---
def check_spam(text):
    model_path = os.path.join(MODELS_DIR, '2_spam_checker_model.sav')
    data_path = os.path.join(DATA_DIR, 'mail_data.csv')
    
    if not os.path.exists(model_path):
        return "Error: Spam model not found."

    df = pd.read_csv(data_path)
    new_df = df.where((pd.notnull(df)), '')
    X = new_df['Message']
    Y = new_df['Category']
    
    # Replicate exact split
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=3)
    
    feature_ext = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
    feature_ext.fit(x_train) # Fit on x_train only, as in original
    
    loaded_model = pickle.load(open(model_path, 'rb'))
    input_data_feature = feature_ext.transform([text])
    
    prediction = loaded_model.predict(input_data_feature)
    
    return "Not spam" if prediction[0] == 1 else "Spam"
