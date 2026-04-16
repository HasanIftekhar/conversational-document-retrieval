#!/usr/bin/env python
# coding: utf-8

# In[1]:


import abc
from collections import Counter
from collections import UserDict as DictClass
from collections import defaultdict
from typing import Dict, List
import math
import pandas as pd
import os
import re
from typing import Any, List
import nltk
import requests
from sqlitedict import SqliteDict


# In[2]:


def dataset():
    # Path to your collection.tsv file
    collection_file_path = 'collection.tsv'

    # Read the contents of collection.tsv using pandas
    collection_df = pd.read_csv(collection_file_path, sep='\t', header=None, names=['PassageID', 'PassageText'])
    
    return collection_df


# In[3]:


CollectionType = Dict[str, Dict[str, List[str]]]
DocumentCollection=DictClass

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
        self.collection = collection
        self.index = index

        if not (field or fields):
            raise ValueError("Either field or fields have to be defined.")

        self.field = field
        self.fields = fields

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
        self.scores = defaultdict(float)  # Reset scores.
        query_term_freqs = Counter(query_terms)

        for term, query_freq in query_term_freqs.items():
            self.score_term(term, query_freq)

        return self.scores

    @abc.abstractmethod
    def score_term(self, term: str, query_freq: int):
        """Scores one query term and updates the accumulated document retrieval
        scores (`self.scores`).

        Params:
            term: Query term
            query_freq: Frequency (count) of the term in the query.
        """
        raise NotImplementedError


class ScorerBM25(Scorer):
    def __init__(
        self,
        collection: DocumentCollection,
        field: str = "body",
        b: float = 0.75,
        k1: float = 1.2,
    ) -> None:
        super(ScorerBM25, self).__init__(collection, index, field)
        self.b = b
        self.k1 = k1

    def score_term(self, term: str, query_freq: int) -> None:
       
        N=len(self.collection)
        nt=0

        self.field="body"
        
        for document_id, document_data in self.collection.items(): 
            for key_,value_ in document_data.items():
                if key_==self.field:
                    if term in value_:
                        nt+=1             

        if nt==0:
            idft=0
        else:
            idft=math.log(N/nt)

        sum_doc_length=0
        for document_id, document_data in self.collection.items():
            for key_,value_ in document_data.items():
                if key_==self.field:
                    sum_doc_length+=len(value_)

        ctd=0
        for document_id, document_data in self.collection.items():
            for key_,value_ in document_data.items():
                if key_==self.field:
                    ctd=value_.count(term)
                    d=len(value_)
            
            val=d/(sum_doc_length/N)
            self.scores[document_id]+=idft*(ctd*(1.0+self.k1))/(ctd+self.k1*(1-self.b+self.b*(val))) 


# In[4]:


nltk.download("stopwords")
STOPWORDS = set(nltk.corpus.stopwords.words("english"))

def preprocess(doc: str) -> List[str]:
    """Preprocesses a string of text.

    Arguments:
        doc: A string of text.

    Returns:
        List of strings.
    """
    return [
        term
        for term in re.sub(r"[^\w]|_", " ", doc).lower().split()
        if term not in STOPWORDS
    ]


class InvertedIndex(SqliteDict):
    def __init__(
        self,
        filename: str = "inverted_index.sqlite",
        fields: List[str] = ["body"],
        new: bool = False,
    ) -> None:
        super().__init__(filename, flag="n" if new else "c")
        
        self.fields = fields
        self.index = {} if new else self
        self.filename=filename
        
        
    def load_data(self,):            
        self.index = SqliteDict(self.filename, autocommit=False)
    
    def return_collection(self,):
        self.load_data()
        return self.index
        
    def print_data(self,):
        self.load_data()
        for key, lists in self.index.items():
            print(key," ",lists)

    def __exit__(self, *exc_info):
        if self.flag == "n":
            self.update(self.index)
            self.commit()
            #print("Index updated.")
        super().__exit__(*exc_info)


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
    dataset_df=collection
    with InvertedIndex(filename, new=True) as index:

        counter=0
        for passage_id, passage_text in zip(dataset_df['PassageID'], dataset_df['PassageText']):
            
            passage_text=preprocess(passage_text if passage_text is not None else '')
            
            index.index[passage_id]={"body": passage_text}

            if counter==num_documents:
                break
            
            counter+=1


# In[5]:


if __name__ == "__main__":
    collection_df=dataset()
    index_file="inverted_index.sqlite"
    num_of_documents=8841823 # Total=8841823
    index_collection(collection_df, index_file,num_of_documents)
    
    index = InvertedIndex(index_file)
    
    scorer_bm25 = ScorerBM25(collection=index.return_collection(), field="body")

    df_queries_train = pd.read_csv("queries_train.csv")

    filename="TREC_RUNFILE.txt"

    for qid,query in zip(df_queries_train["qid"],df_queries_train["query"]):
        preprocessed_query=preprocess(query)

        scores_bm25 = scorer_bm25.score_collection(preprocessed_query)

        sorted_dict = dict(sorted(scores_bm25.items(), key=lambda item: item[1], reverse=True))
        top_scores = dict(list(sorted_dict.items())[:1000]) # Need first 1000 results

        with open(filename, 'a+') as file:
            count=1
            for doc_ID,bm25_score in top_scores.items():
                file.write(str(qid)+" "+"Q0"+" "+str(doc_ID)+" "+str(count)+" "+str(bm25_score)+" "+"BM25"+'\n')

                count+=1
    
    index.close()
    print("Code ran successfully")

