#!/usr/bin/env python
# coding: utf-8

# In[77]:


from rank_bm25 import BM25Okapi
import numpy as np


# In[ ]:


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


# In[78]:


# Download the NLTK stopwords
nltk.download("stopwords")
STOPWORDS = set(nltk.corpus.stopwords.words("english"))  # Load English stopwords

# Define a function for text preprocessing
def preprocess(doc):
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


# In[79]:


# Define a function to read the dataset
def dataset():
    # Path to your collection.tsv file
    collection_file_path = 'collection.tsv'

    # Read the contents of collection.tsv using pandas
    collection_df = pd.read_csv(collection_file_path, sep='\t', header=None, names=['PassageID', 'PassageText'])
    
    return collection_df


# In[80]:


print("READING DATASET")
dataset = dataset()
print("FINISHED READING DATASET\n")

tokenized_corpus=[]
for passage_id, passage_text in zip(dataset['PassageID'], dataset['PassageText']):
    passage_text = preprocess(passage_text if passage_text is not None else '')
    
    tokenized_corpus.append(passage_text)
    
#print(tokenized_corpus)
print("RUNNING BM25 API")
bm25 = BM25Okapi(tokenized_corpus)
print("Completed BM25 API\n")


# In[81]:


df_queries_train = pd.read_csv("queries_train.csv")

# Define an output filename
filename = "TREC_RUNFILE.txt"

# Loop through query data
countee=1
for qid, query in zip(df_queries_train["qid"], df_queries_train["query"]):
    print("Query",str(countee))
    countee+=1
    preprocessed_query = preprocess(query)  # Preprocess the query text

    print("BM25 SCORING STARTING")
    doc_scores = bm25.get_scores(preprocessed_query)
    sorted_indices = np.argsort(doc_scores)[::-1]
    arr_sorted = doc_scores[sorted_indices]
    print("ScorIng Complete")

    first_1000_only=1
    with open(filename, 'a+') as file:
        print("Writing in to text file\n")
        count = 1
        for doc_ID, bm25_score in zip(sorted_indices,arr_sorted):
            file.write(str(qid) + " " + "Q0" + " " + str(doc_ID) + " " + str(count) + " " + str(bm25_score) + " " + "BM25" + '\n')  # Write results to an output file
            
            if first_1000_only==1000:
                break
            
            first_1000_only+=1
            
            count += 1

print("Code ran successfully")  # Print a success message

