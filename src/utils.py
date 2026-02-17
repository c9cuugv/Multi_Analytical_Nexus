import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download required nltk data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Initialize global instances to be reused
port_stem = PorterStemmer()
stop_words = set(stopwords.words('english'))

def stemming(content):
    """
    Applies stemming to the input text content.
    """
    if not isinstance(content, str):
        return ""

    stemmed_con = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_con = stemmed_con.lower()
    stemmed_con = stemmed_con.split()
    stemmed_con = [port_stem.stem(word) for word in stemmed_con if word not in stop_words]
    return ' '.join(stemmed_con)

def preprocess_text(text):
    """Clean and normalize text for better processing."""
    if not text:
        return ""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Ensure proper spacing after punctuation
    text = re.sub(r'([.!?])([A-Z])', r'\1 \2', text)
    return text
