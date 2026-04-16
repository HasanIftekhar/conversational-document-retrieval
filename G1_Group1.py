#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python
# coding: utf-8

# Import necessary libraries and modules
import abc  # Abstract Base Classes module for defining abstract classes and methods
from collections import Counter  # Counter class for counting elements in lists/dicts
from collections import UserDict as DictClass  # Alias UserDict as DictClass
from collections import defaultdict  # Default dictionary for handling missing keys
from typing import Dict, List  # Type hints for function arguments and return values
import math  # Math functions and constants
import pandas as pd  # Data manipulation library for handling data in tabular format
import os  # Operating system functions
import re  # Regular expression operations for text processing
from typing import Any, List  # Additional type hints
import nltk  # Natural Language Toolkit for natural language processing
import requests  # HTTP library for sending HTTP requests
from sqlitedict import SqliteDict  # Library for storing a dictionary in an SQLite database

# Define a function to read the dataset
def dataset():
    # Path to your collection.tsv file
    collection_file_path = 'collection.tsv'

    # Read the contents of collection.tsv using pandas
    collection_df = pd.read_csv(collection_file_path, sep='\t', header=None, names=['PassageID', 'PassageText'])
    
    return collection_df

# Define types for the document collection
CollectionType = Dict[str, Dict[str, List[str]]]
DocumentCollection = DictClass

# Define an abstract Scorer class
class Scorer(abc.ABC):
    def __init__(
        self,
        collection: DocumentCollection,
        field: str = None,
        fields: List[str] = None,
    ):
        """Interface for the scorer class.

        Args:
            collection: Collection of documents. Needed to calculate document
                statistical information.
            field (optional): Single field to use in scoring.. Defaults to None.
            fields (optional): List of fields to use in scoring. Defaults to
                None.

        Raises:
            ValueError: Either field or fields need to be specified.
        """
        self.collection = collection  # Store the collection of documents
        self.index = index  # Index is defined here

        if not (field or fields):
            raise ValueError("Either field or fields have to be defined.")  # Raise an error if neither field nor fields are defined

        self.field = field  # Store the field for scoring
        self.fields = fields  # Store the list of fields for scoring

        # Score accumulator for the query that is currently being scored.
        self.scores = None

    def score_collection(self, query_terms: List[str]):
        """Scores all documents in the collection using term-at-a-time query
        processing.

        Params:
            query_term: Sequence (list) of query terms.

        Returns:
            Dict with doc_ids as keys and retrieval scores as values.

        """
        self.scores = defaultdict(float)  # Initialize a defaultdict to store retrieval scores
        query_term_freqs = Counter(query_terms)  # Count the frequency of each query term

        for term, query_freq in query_term_freqs.items():
            self.score_term(term, query_freq)  # Score each query term and update the scores

        return self.scores  # Return the retrieval scores as a dictionary

    @abc.abstractmethod
    def score_term(self, term: str, query_freq: int):
        """Scores one query term and updates the accumulated document retrieval
        scores (`self.scores`).

        Params:
            term: Query term
            query_freq: Frequency (count) of the term in the query.
        """
        raise NotImplementedError

# Define a BM25 Scorer class that inherits from Scorer
class ScorerBM25(Scorer):
    def __init__(
        self,
        collection: DocumentCollection,
        field: str = "body",
        b: float = 0.75,
        k1: float = 1.2,
    ) -> None:
        super(ScorerBM25, self).__init__(collection, index, field)  # Call the constructor of the parent class
        self.b = b  # BM25 parameter 'b'
        self.k1 = k1  # BM25 parameter 'k1'

    def score_term(self, term: str, query_freq: int) -> None:
        N = len(self.collection)  # Total number of documents in the collection
        nt = 0  # Initialize the term frequency in the collection
        self.field = "body"  # Set the field to "body" (it should be defined properly)

        # Iterate through documents in the collection
        for document_id, document_data in self.collection.items(): 
            for key_, value_ in document_data.items():
                if key_ == self.field:
                    if term in value_:
                        nt += 1  # Increment nt if the term is found in the document

        if nt == 0:
            idft = 0  # Set idft to 0 if nt is 0
        else:
            idft = math.log(N / nt)  # Calculate the inverse document frequency

        sum_doc_length = 0  # Initialize the sum of document lengths
        for document_id, document_data in self.collection.items():
            for key_, value_ in document_data.items():
                if key_ == self.field:
                    sum_doc_length += len(value_)  # Sum the lengths of documents in the collection

        ctd = 0  # Initialize the count of term occurrences in a document
        for document_id, document_data in self.collection.items():
            for key_, value_ in document_data.items():
                if key_ == self.field:
                    ctd = value_.count(term)  # Count the occurrences of the term in the document
                    d = len(value_)  # Length of the document
            
            val = d / (sum_doc_length / N)  # Calculate val based on document length
            self.scores[document_id] += idft * (ctd * (1.0 + self.k1)) / (ctd + self.k1 * (1 - self.b + self.b * (val)))  # Calculate and update the BM25 score

# Download the NLTK stopwords
nltk.download("stopwords")
STOPWORDS = set(nltk.corpus.stopwords.words("english"))  # Load English stopwords

# Define a function for text preprocessing
def preprocess(doc: str) -> List[str]:
    """Preprocesses a string of text.

    Arguments:
        doc: A string of text.

    Returns:
        List of strings.
    """
    return [
        term
        for term in re.sub(r"[^\w]|_", " ", doc).lower().split()  # Split text into words and remove non-alphanumeric characters
        if term not in STOPWORDS  # Filter out stopwords
    ]

# Define an InvertedIndex class that inherits from SqliteDict
class InvertedIndex(SqliteDict):
    def __init__(
        self,
        filename: str = "inverted_index.sqlite",
        fields: List[str] = ["body"],
        new: bool = False,
    ) -> None:
        super().__init__(filename, flag="n" if new else "c")  # Initialize the SqliteDict

        self.fields = fields  # Store the list of fields for indexing
        self.index = {} if new else self  # Initialize the index as an empty dictionary or load existing data
        self.filename = filename  # Store the filename

    def load_data(self,):            
        self.index = SqliteDict(self.filename, autocommit=False)  # Load data from the SQLite database

    def return_collection(self,):
        self.load_data()  # Load data from the database
        return self.index  # Return the index as a collection of documents

    def print_data(self,):
        self.load_data()  # Load data from the database
        for key, lists in self.index.items():
            print(key, " ", lists)  # Print the data in the index

    def __exit__(self, *exc_info):
        if self.flag == "n":
            self.update(self.index)
            self.commit()
            #print("Index updated.")
        super().__exit__(*exc_info)

# Define a function to index the collection
def index_collection(
    collection,
    filename: str = "inverted_index.sqlite",
    num_documents: int = 595037,
) -> None:
    """Builds an inverted index from a document collection.

    Note: Our msmarco-passage.tar has 8841823 docs.

    Args:
        collection: dataframe containing the dataset
        filename: Sqlite filename to save index to.
        num_documents: Number of documents to index.
    """
    dataset_df = collection
    with InvertedIndex(filename, new=True) as index:

        counter = 0
        for passage_id, passage_text in zip(dataset_df['PassageID'], dataset_df['PassageText']):
            
            passage_text = preprocess(passage_text if passage_text is not None else '')
            
            index.index[passage_id] = {"body": passage_text}  # Index each document with its passage text

            if counter == num_documents:
                break
            
            counter += 1

# Check if the script is executed as the main program
if __name__ == "__main__":
    # Load the dataset
    collection_df = dataset()
    index_file = "inverted_index.sqlite"
    num_of_documents = 8841823 #8841823  # Total number of documents in the collection

    # Index the collection
    index_collection(collection_df, index_file, num_of_documents)
    
    # Create an InvertedIndex instance
    index = InvertedIndex(index_file)
    
    # Create a BM25 Scorer instance
    scorer_bm25 = ScorerBM25(collection=index.return_collection(), field="body")

    # Read query data from a CSV file
    df_queries_train = pd.read_csv("queries_train.csv")

    # Define an output filename
    filename = "TREC_RUNFILE.txt"

    # Loop through query data
    for qid, query in zip(df_queries_train["qid"], df_queries_train["query"]):
        preprocessed_query = preprocess(query)  # Preprocess the query text

        scores_bm25 = scorer_bm25.score_collection(preprocessed_query)  # Score the query using BM25

        sorted_dict = dict(sorted(scores_bm25.items(), key=lambda item: item[1], reverse=True))  # Sort the scores
        top_scores = dict(list(sorted_dict.items())[:1000])  # Get the top 1000 results

        with open(filename, 'a+') as file:
            count = 1
            for doc_ID, bm25_score in top_scores.items():
                file.write(str(qid) + " " + "Q0" + " " + str(doc_ID) + " " + str(count) + " " + str(bm25_score) + " " + "BM25" + '\n')  # Write results to an output file

                count += 1
    
    index.close()  # Close the InvertedIndex instance
    print("Code ran successfully")  # Print a success message

