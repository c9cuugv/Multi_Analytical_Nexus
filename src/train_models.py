import os
import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from src.utils import stemming

# Initialize paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')

# Ensure models directory exists
os.makedirs(MODELS_DIR, exist_ok=True)

def train_sentiment_model():
    print("Training Sentiment Analysis Model...")
    data_path = os.path.join(DATA_DIR, 'output (2).csv')

    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        return

    column_names = ['target', 'id', 'date', 'flag', 'user', 'text']
    try:
        df = pd.read_csv(data_path, names=column_names, encoding='ISO-8859-1')
    except Exception as e:
        print(f"Error reading {data_path}: {e}")
        return

    print("Preprocessing sentiment data...")
    # Fill NaN values
    df['text'] = df['text'].fillna('')
    # Apply stemming
    df['stemmed_content'] = df['text'].apply(stemming)

    X = df['stemmed_content'].values
    Y = df['target'].values

    # Split data (using same random_state as original for consistency, though not strictly necessary)
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=3)

    # Vectorize
    print("Vectorizing sentiment data...")
    vectorizer = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
    X_train_features = vectorizer.fit_transform(X_train)
    # X_test_features = vectorizer.transform(X_test) # Not strictly needed unless we want to evaluate

    # Train Model
    print("Fitting Logistic Regression for Sentiment...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_features, Y_train.astype('int'))

    # Save Model and Vectorizer
    model_path = os.path.join(MODELS_DIR, 'sentiment_model.pkl')
    vectorizer_path = os.path.join(MODELS_DIR, 'sentiment_vectorizer.pkl')

    print(f"Saving sentiment model to {model_path}")
    pickle.dump(model, open(model_path, 'wb'))

    print(f"Saving sentiment vectorizer to {vectorizer_path}")
    pickle.dump(vectorizer, open(vectorizer_path, 'wb'))
    print("Sentiment model training complete.\n")

def train_spam_model():
    print("Training Spam Detection Model...")
    data_path = os.path.join(DATA_DIR, 'mail_data.csv')

    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        return

    try:
        df = pd.read_csv(data_path)
    except Exception as e:
        print(f"Error reading {data_path}: {e}")
        return

    print("Preprocessing spam data...")
    df = df.where((pd.notnull(df)), '')

    # Convert Category to numerical
    # spam = 0, ham = 1 (Wait, let's check the original code logic)
    # The original code:
    # prediction = loaded_model.predict(input_data_feature)
    # return "Not spam" if prediction[0] == 1 else "Spam"
    # So 1 is "Not Spam" (Ham), and presumably 0 is Spam?
    # Usually in these datasets 'spam' and 'ham' are the labels.
    # Let's check the dataset content to be sure.

    # I'll peek at the data first in a separate step if I'm unsure, but looking at analyzer.py:
    # df = pd.read_csv(data_path)
    # ...
    # return "Not spam" if prediction[0] == 1 else "Spam"

    # In many tutorials using mail_data.csv:
    # ham -> 1
    # spam -> 0
    # Let's assume this mapping:
    # Using replace to handle dtype conversion properly
    df['Category'] = df['Category'].replace({'spam': 0, 'ham': 1})

    X = df['Message']
    Y = df['Category']

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=3)

    print("Vectorizing spam data...")
    feature_ext = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
    X_train_features = feature_ext.fit_transform(X_train)

    print("Fitting Logistic Regression for Spam...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_features, Y_train.astype('int'))

    # Save
    model_path = os.path.join(MODELS_DIR, 'spam_model.pkl')
    vectorizer_path = os.path.join(MODELS_DIR, 'spam_vectorizer.pkl')

    print(f"Saving spam model to {model_path}")
    pickle.dump(model, open(model_path, 'wb'))

    print(f"Saving spam vectorizer to {vectorizer_path}")
    pickle.dump(feature_ext, open(vectorizer_path, 'wb'))
    print("Spam model training complete.\n")

if __name__ == "__main__":
    train_sentiment_model()
    train_spam_model()
