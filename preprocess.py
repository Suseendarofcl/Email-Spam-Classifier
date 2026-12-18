import string
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer


# Download required NLTK resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')


# Create stemmer
stemmer = PorterStemmer()

# Get English stopwords
stop_words = set(stopwords.words('english'))


def preprocess(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = "".join(
        char for char in text
        if char not in string.punctuation
    )

    # Tokenize
    words = word_tokenize(text)

    # Remove stopwords
    words = [
        word for word in words
        if word not in stop_words
    ]

    # Apply stemming
    words = [
        stemmer.stem(word)
        for word in words
    ]

    # Join words back together
    return " ".join(words)