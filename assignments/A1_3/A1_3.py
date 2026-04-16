from typing import List, Tuple, Union
import nltk
from numpy import ndarray
from nltk.corpus import stopwords
nltk.download('stopwords')
import string
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def load_data(path: str) -> Tuple[List[str], List[int]]:
    """Loads data from file. Each except first (header) is a datapoint
    containing ID, Label, Email (content) separated by "\t". Lables should be
    changed into integers with 1 for "spam" and 0 for "ham".

    Args:
        path: Path to file from which to load data

    Returns:
        List of email contents and a list of lobels coresponding to each email.
    """
    emails = []
    labels = []

    with open(path, 'r', encoding='utf-8') as file:
        # Skip header
        next(file)

        for line in file:
            parts = line.strip().split('\t')
            if len(parts) == 3:
                email = parts[2].replace('""', '"')
                label = 1 if parts[1] == 'spam' else 0
                emails.append(email)
                labels.append(label)

    return emails, labels


def preprocess(doc: str) -> str:
    """Preprocesses text to prepare it for feature extraction.

    Args:
        doc: String comprising the unprocessed contents of some email file.

    Returns:
        String comprising the corresponding preprocessed text.
    """
    # TODO
    # Remove punctuation
    translator = str.maketrans('', '', string.punctuation)
    doc = doc.translate(translator)

    # Tokenize+remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = doc.split()
    tokens = [word for word in tokens if word.lower() not in stop_words]

    
    preprocessed_text = ' '.join(tokens)

    return preprocessed_text



def preprocess_multiple(docs: List[str]) -> List[str]:
    """Preprocesses multiple texts to prepare them for feature extraction.

    Args:
        docs: List of strings, each consisting of the unprocessed contents
            of some email file.

    Returns:
        List of strings, each comprising the corresponding preprocessed
            text.
    """
    # TODO
    preprocessed_docs = [preprocess(doc) for doc in docs]
    return preprocessed_docs



def extract_features(train_dataset: List[str], test_dataset: List[str]) -> Tuple[csr_matrix, csr_matrix]:
    """Extracts feature vectors from a preprocessed train and test datasets.

    Args:
        train_dataset: List of strings, each consisting of the preprocessed
            email content.
        test_dataset: List of strings, each consisting of the preprocessed
            email content.

    Returns:
        A tuple of of two lists. The lists contain extracted features for 
          training and testing dataset respectively.
    """
    # TODO
    
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_dataset)
    X_test = vectorizer.transform(test_dataset)

    return X_train, X_test


def train(X: ndarray, y: List[int]) -> object:
    """Trains a classifier on extracted feature vectors.

    Args:
        X: Numerical array-like object (2D) representing the instances.
        y: Numerical array-like object (1D) representing the labels.

    Returns:
        A trained model object capable of predicting over unseen sets of
            instances.
    """
    # TODO
    clf = MultinomialNB()
    clf.fit(X, y)
    return clf


def evaluate(y: List[int], y_pred: List[int]) -> Tuple[float, float, float, float]:
    """Evaluates a model's predictive performance with respect to a labeled
    dataset.

    Args:
        y: Numerical array-like object (1D) representing the true labels.
        y_pred: Numerical array-like object (1D) representing the predicted
            labels.

    Returns:
        A tuple of four values: recall, precision, F_1, and accuracy.
    """
    # TODO
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)

    return recall, precision, f1, accuracy





if __name__ == "__main__":
    print("Loading data...")
    train_data_raw, train_labels = load_data("C:/Users/Hasan/OneDrive/Desktop/data/scratch/dat640-2022/assignments/A1_3/data/train.tsv")
    test_data_raw, test_labels = load_data("C:/Users/Hasan/OneDrive/Desktop/data/scratch/dat640-2022/assignments/A1_3/data/data/test.tsv")

    print("Processing data...")
    train_data = preprocess_multiple(train_data_raw)
    test_data = preprocess_multiple(test_data_raw)

    print("Extracting features...")
    train_feature_vectors, test_feature_vectors = extract_features(
        train_data, test_data
    )

    print("Training...")
    classifier = train(train_feature_vectors, train_labels)

    print("Applying model on test data...")
    predicted_labels = classifier.predict(test_feature_vectors)

    print("Evaluating")
    recall, precision, f1, accuracy = evaluate(test_labels, predicted_labels)

    print(f"Recall:\t{recall}")
    print(f"Precision:\t{precision}")
    print(f"F1:\t{f1}")
    print(f"Accuracy:\t{accuracy}")
