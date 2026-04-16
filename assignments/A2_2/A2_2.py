import abc
from collections import Counter
from collections import UserDict as DictClass
from collections import defaultdict
from typing import Dict, List
import pytest
import math

CollectionType = Dict[str, Dict[str, List[str]]]


class DocumentCollection(DictClass):
    """Document dictionary class with helper functions."""

    def get_doc_ids(self):
        return list(self.keys())
    def total_field_length(self, field: str) -> int:
        """Total number of terms in a field for all documents."""
        return sum(len(fields[field]) for fields in self.values())

    def avg_field_length(self, field: str) -> float:
        """Average number of terms in a field across all documents."""
        return self.total_field_length(field) / len(self)

    def get_field_documents(self, field: str) -> Dict[str, List[str]]:
        """Dictionary of documents for a single field."""
        return {
            doc_id: doc[field] for (doc_id, doc) in self.items() if field in doc
        }



class Scorer(abc.ABC):
    def __init__(
        self,
        collection: DocumentCollection,
        index: CollectionType,
        field: str = None,
        fields: List[str] = None,
    ):
        """Interface for the scorer class.

        Args:
            collection: Collection of documents. Needed to calculate document
                statistical information.
            index: Index to use for calculating scores.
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
            (It may be assumed that documents that are not present in this dict
            have a retrival score of 0.)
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


class SimpleScorer(Scorer):
    def score_term(self, term: str, query_freq: int) -> None:
        if term in self.index['body']:
            for doc_id in self.collection.get_doc_ids():
                doc_freq = sum(freq for d, freq in self.index['body'][term] if d == doc_id)
                query_term_score = doc_freq * query_freq  # w_{t,d} * w_{t,q}
                self.scores[doc_id] += query_term_score
        else:
            # Term not found in the index
            for doc_id in self.collection.get_doc_ids():
                self.scores[doc_id] += 0



class ScorerBM25(Scorer):
    def __init__(
        self,
        collection: DocumentCollection,
        index: CollectionType,
        field: str = "body",
        b: float = 0.75,
        k1: float = 1.2,
    ) -> None:
        super(ScorerBM25, self).__init__(collection, index, field)
        self.b = b
        self.k1 = k1

    def score_term(self, term: str, query_freq: int) -> None:
        # TODO
        total_documents = len(self.collection)
        docs_with_term = 0
        
        for document_id, document_data in self.collection.items(): 
            for key, value in document_data.items():
                if key == self.field:
                    if term in value:
                        docs_with_term += 1             

        idf_term = math.log(total_documents / docs_with_term)

        sum_doc_length = 0
        for document_id, document_data in self.collection.items():
            for key, value in document_data.items():
                if key == self.field:
                    sum_doc_length += len(value)

        term_count_doc = 0
        for document_id, document_data in self.collection.items():
            for key, value in document_data.items():
                if key == self.field:
                    term_count_doc = value.count(term)
                    doc_length = len(value)
            
            val = doc_length / (sum_doc_length / total_documents)
            self.scores[document_id] += idf_term * (term_count_doc * (1.0 + self.k1)) / (term_count_doc + self.k1 * (1 - self.b + self.b * val))



class ScorerLM(Scorer):
    def __init__(
        self,
        collection: DocumentCollection,
        index: CollectionType,
        field: str = "body",
        smoothing_param: float = 0.1,
    ):
        super(ScorerLM, self).__init__(collection, index, field)
        self.smoothing_param = smoothing_param

    def score_term(self, term: str, query_freq: int) -> None:
        term_frequency_in_collection = 0
        for field_name, field_data in self.index.items(): 
            for term_key, term_data in field_data.items():
                if term_key == term:
                    for doc_term_info in term_data:
                        term_frequency_in_collection += doc_term_info[1]        
        
        max_likelihood_estimation = term_frequency_in_collection / self.collection.total_field_length(self.field)
        
        for document_id, document_data in self.collection.items():
            for field_name, field_value in document_data.items():
                if field_name == self.field:
                    term_frequency_in_doc = field_value.count(term)
                    total_terms_in_doc = len(field_value)
            
            self.scores[document_id] += query_freq * math.log((1 - self.smoothing_param) * (term_frequency_in_doc / total_terms_in_doc) + (self.smoothing_param * max_likelihood_estimation))



class ScorerBM25F(Scorer):
    def __init__(
        self,
        collection: DocumentCollection,
        index: CollectionType,
        fields: List[str] = ["title", "body"],
        field_weights: List[float] = [0.2, 0.8],
        bi: List[float] = [0.75, 0.75],
        k1: float = 1.2,
    ) -> None:
        super(ScorerBM25F, self).__init__(collection, index, fields=fields)
        self.field_weights = field_weights
        self.bi = bi
        self.k1 = k1

    def score_term(self, term: str, query_freq: int) -> None:

        total_documents = len(self.collection)
        docs_with_term  = 0

        for document_id, document_data in self.collection.items(): 
            term_found_in_doc=False
            for fields_,fields_data in document_data.items():
                if fields_ in self.fields:
                    if term in fields_data and term_found_in_doc==False:
                        docs_with_term +=1
                        term_found_in_doc=True
        
        idft=math.log(total_documents /docs_with_term )
        
        for document_id, document_data in self.collection.items():
            ctd_tilda=0
            for fields_,fields_data in document_data.items():
                if fields_ in self.fields :

                    field_index=0
                    for i in self.fields:
                        if fields_ == i:
                            break
                        field_index+=1
                
                    sum_doc_length=0
                    for document_idd, document_datad in self.collection.items():
                        for key_,value_ in document_datad.items():
                            if key_==fields_ :
                                sum_doc_length += len(value_)
                
                    avgdl=sum_doc_length/total_documents
                                        
                    ctd = fields_data.count(term)
                    d = len(fields_data)
                    ctd_tilda += self.field_weights[field_index] * ctd / (1-self.bi[field_index] + self.bi[field_index] * (d / avgdl))
           
            self.scores[document_id] += idft * ctd_tilda / (self.k1 + ctd_tilda)



class ScorerMLM(Scorer):
    def __init__(
        self,
        collection: DocumentCollection,
        index: CollectionType,
        fields: List[str] = ["title", "body"],
        field_weights: List[float] = [0.2, 0.8],
        smoothing_param: float = 0.1,
    ):
        super(ScorerMLM, self).__init__(collection, index, fields=fields)
        self.field_weights = field_weights
        self.smoothing_param = smoothing_param

    def score_term(self, term: str, query_freq: int) -> None:
        N = len(self.collection)  

        for doc_id in self.collection.get_doc_ids():
            doc_score = 0.0  

            for i, field in enumerate(self.fields):
                f_t_di = self.collection[doc_id][field].count(term)
                length_di = len(self.collection[doc_id][field])

                sum_f_t_d_i = sum(doc[field].count(term) for doc in self.collection.values())
                sum_length_d_i = sum(len(doc[field]) for doc in self.collection.values())


                #Jelinek-Mercer
                p_t_di = ((1 - self.smoothing_param) * f_t_di / length_di) + (self.smoothing_param * sum_f_t_d_i / sum_length_d_i)

                doc_score += self.field_weights[i] * math.log(p_t_di)

            self.scores[doc_id] += query_freq * doc_score
