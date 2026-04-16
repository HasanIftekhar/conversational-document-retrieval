import abc
import math
import time
from collections import Counter
from typing import Any, Dict, List

from elasticsearch import Elasticsearch

_DEFAULT_FIELD = "body"


class Entity:
    def __init__(self, doc_id: str, stats: Dict[str, Dict[str, Any]]):
        """Representation of an entity.

        Args:
          doc_id: Document id
          stats: Term vector stats from elasticsearch. Keys are field and
            values are term and field statistics.
        """
        self.doc_id = doc_id
        self._stats = stats
        self._terms = {}

    def term_stats(self, term: str, field: str = _DEFAULT_FIELD) -> Dict[str, Any]:
        """Term statistics including term frequency and total term frequency."""
        return self._stats[field]["terms"].get(term)

    def field_stats(self, field: str = _DEFAULT_FIELD):
        """Field statistics including sum of total term frequency."""
        return self._stats[field]["field"]

    def terms(self, field: str = _DEFAULT_FIELD) -> List[str]:
        """Reconstructed document field from indexed positional information."""
        if field in self._terms:
            return self._terms[field]

        pos = {
            token["position"]: term
            for term, tinfo in self._stats[field]["terms"].items()
            for token in tinfo["tokens"]
        }
        self._terms[field] = [None] * (max(pos.keys()) + 1)
        for p, term in pos.items():
            self._terms[field][p] = term
        return self._terms[field]

    def length(self, field: str = _DEFAULT_FIELD) -> int:
        """Length of the document field."""
        return sum(term["term_freq"] for term in self._stats[field]["terms"].values())


class ElasticsearchCollection:
    def __init__(self, index_name):
        """Interface to an Elasticsearch index.

        Args:
          index_name: Name of the index to use.
        """
        self._index_name = index_name
        self.es = Elasticsearch()

    def baseline_retrieval(
        self, query: str, k: int = 100, field: str = None
    ) -> List[str]:
        """Performs baseline retrieval on index.

        Args:
          query: A string of text, space separated terms.
          k: Number of documents to return.
          field: If specified, match only on the specified field.

        Returns:
          A list of entity IDs as strings, up to k of them, in descending
          order of scores.
        """
        res = self.es.search(
            index=self._index_name,
            q=query if not field else None,
            query={"match": {field: query}} if field else None,
            size=k,
        )
        return [x["_id"] for x in res["hits"]["hits"]]

    def get_query_terms(self, text: str) -> List[str]:
        """Analyzes text with the same pipeline that was used for indexing
        documents. It returns None in place of a term if it was removed (e.g.,
        using stopword removal).

        Args:
          text: Text to analyze.

        Returns:
          List of terms.
        """
        tokens = self.es.indices.analyze(index=self._index_name, body={"text": text})[
            "tokens"
        ]
        query_terms = [None] * (
            max(tokens, key=lambda x: x["position"])["position"] + 1
        )
        for token in tokens:
            query_terms[token["position"]] = token["token"]
        return query_terms

    def get_document(self, doc_id: str) -> Entity:
        """Generates entity representation given document id."""
        tv = self.es.termvectors(
            index=self._index_name,
            id=doc_id,
            term_statistics=True,
        )["term_vectors"]

        return Entity(
            doc_id,
            stats={
                field: {
                    "terms": tv[field]["terms"],
                    "field": tv[field]["field_statistics"],
                }
                for field in tv
            },
        )

    def index(self, collection: Dict[str, Any], settings: Dict[str, Any]):
        if self.es.indices.exists(index=self._index_name):
            self.es.indices.delete(index=self._index_name)
        self.es.indices.create(index=self._index_name, mappings=settings)
        for doc_id, doc in collection.items():
            self.es.index(document=doc, id=doc_id, index=self._index_name)
        time.sleep(10)

class Scorer(abc.ABC):
    def __init__(
        self,
        collection: ElasticsearchCollection,
        feature_weights=[0.85, 0.1, 0.05],
        mu: float = 100,
        window: int = 3,
    ):
        """Interface for the scorer class.

        Args:
          collection: Collection of documents. Needed to calculate document
            statistical information.
          feature_weights: Weights associated with each feature function
          mu: Smoothing parameter
          window: Window for unordered feature function.
        """
        if not sum(feature_weights) == 1:
            raise ValueError("Feature weights should sum to 1.")

        self.collection = collection
        self.feature_weights = feature_weights
        self.mu = mu
        self.window = window

    def score_collection(self, query: str, k: int = 100):
        """Scores all documents in the collection using document-at-a-time query
        processing.

        Args:
          query: Sequence (list) of query terms.
          k: Number of documents to return

        Returns:
          Dict with doc_ids as keys and retrieval scores as values. (It may be
          assumed that documents that are not present in this dict have a
          retrival score of 0.)
        """
        # TODO
        doc_ids = self.collection.baseline_retrieval(query, k)
        documents = [self.collection.get_document(doc_id) for doc_id in doc_ids]
        query_terms = self.collection.get_query_terms(query)

        lT, lO, lU = self.feature_weights
        return {
            doc.doc_id: (
                lT * self.unigram_matches(query_terms, doc)
                + lO * self.ordered_bigram_matches(query_terms, doc, documents)
                + lU * self.unordered_bigram_matches(query_terms, doc, documents)
            )
            for doc in documents
        }

    def _get_term_ttf(self, term, field=_DEFAULT_FIELD):
        """Returns total term frequency for term."""
        hits = self.collection.baseline_retrieval(term, k=1, field=field)
        if len(hits) == 0:
            return 0

        doc = self.collection.get_document(hits[0])
        return doc.term_stats(term, field)["ttf"]

    @abc.abstractmethod
    def unigram_matches(
            self, query_terms: List[str], doc: Entity, documents: List[Entity]
        ) -> float:
          """Returns unigram matches based on smoothed entity language model.

        Args:
          query_terms: List of query terms.
          doc: Entity for which we are calculating the score.

        Returns:
          Score for unigram matches for document
          """
          mu = self.mu  # assuming mu is a property of the class
          
          def c(qi, e: Entity) -> int:
              """Returns the raw term frequency of qi in the description of e."""
              return e.description.split().count(qi)
          
          def P_U(qi) -> float:
              """Computes the background language model for the unigram qi."""
              numerator = sum(c(qi, e) for e in documents)
              denominator = sum(len(e.description.split()) for e in documents)
              return numerator / denominator
          
          score = 0

          # Loop over terms in the query
          for qi in query_terms:
              
              le = len(doc.description.split())  # number of terms in the entity description
              
              term_value = (c(qi, doc) + mu * P_U(qi)) / (le + mu)
              score += math.log(term_value) if term_value > 0 else 0
          
          return score




    @abc.abstractmethod
    def ordered_bigram_matches(
        self, query_terms: List[str], doc: Entity, documents: List[Entity]
    ) -> float:
        """Returns ordered bigram matches based on smoothed entity language
        model.

        Args:
          query_terms: List of query terms
          doc: Entity we wish to score
          documents: List of all entities in the collection

        Returns:
          Score for ordered bigram matches for document
        """
        mu = self.mu  # assuming the smoothing parameter mu is an instance variable
        
        def c(qi, qi_plus_1, e: Entity) -> int:
            """Returns the number of times the terms qi and qi_plus_1 occur in this exact order in the description of e."""
            return e.description.count(qi + " " + qi_plus_1)
        
        def P_O(qi, qi_plus_1) -> float:
            """Computes the background language model for the ordered bigram."""
            numerator = sum(c(qi, qi_plus_1, e) for e in documents)
            denominator = sum(len(e.description.split()) for e in documents)
            return numerator / denominator
        
        score = 0

        # Loop over consecutive terms in the query
        for idx in range(len(query_terms) - 1):
            qi, qi_plus_1 = query_terms[idx], query_terms[idx + 1]
            
            le = len(doc.description.split())  # assuming the description is a string, split by space
            
            term_value = (c(qi, qi_plus_1, doc) + mu * P_O(qi, qi_plus_1)) / (le + mu)
            score += math.log(term_value) if term_value > 0 else 0
        
        return score


    @abc.abstractmethod
    def unordered_bigram_matches(
        self, query_terms: List[str], doc: Entity, documents: List[Entity]
    ) -> float:
        """Returns unordered bigram matches based on smoothed entity language
        model.

        Args:
          query_terms: List of query terms
          doc: Entity we wish to score
          documents: List of all entities in the collection

        Returns:
          Score for unordered bigram matches for document
        """
        mu = self.mu  # assuming mu is a property of the class
        omega = 5  # assuming an arbitrary window size of 5 for unordered bigram
        
        def c_U(qi, qj, e: Entity) -> int:
            """Counts the co-occurrence of terms qi and qj in e within an unordered window."""
            terms = e.description.split()
            count = 0
            for idx, term in enumerate(terms[:-1]):
                if term == qi and qj in terms[idx+1:idx+1+omega]:
                    count += 1
                elif term == qj and qi in terms[idx+1:idx+1+omega]:
                    count += 1
            return count
        
        def P_U(qi, qj) -> float:
            """Computes the background language model for the unordered bigram (qi, qj)."""
            numerator = sum(c_U(qi, qj, e) for e in documents)
            denominator = sum(len(e.description.split()) - 1 for e in documents)  # subtracting 1 for bigram
            return numerator / denominator if denominator != 0 else 0
        
        score = 0

        # Loop over pairs of terms in the query
        for i in range(len(query_terms) - 1):
            qi, qj = query_terms[i], query_terms[i+1]
            
            le = len(doc.description.split())  # number of terms in the entity description
            
            term_value = (c_U(qi, qj, doc) + mu * P_U(qi, qj)) / (le + mu)
            score += math.log(term_value) if term_value > 0 else 0
        
        return score



class SDMScorer(Scorer):
    def unigram_matches(self, query_terms: List[str], doc: Entity) -> float:
        """Returns unigram matches based on smoothed entity language model.

        Args:
          query_terms: List of query terms.
          doc: Entity for which we are calculating the score.

        Returns:
          Score for unigram matches for document
        """
        total = 0
        l_e = doc.length()
        sum_ttf = doc.field_stats()["sum_ttf"]

        for term, freq in Counter(query_terms).items():
            term_stats = doc.term_stats(term)
            if term_stats:
                cqe = term_stats["term_freq"]
                ttf = term_stats["ttf"]
            else:
                cqe = 0
                ttf = self._get_term_ttf(term)

            if ttf == 0:
                continue

            total += freq * math.log((cqe + self.mu * ttf / sum_ttf) / (l_e + self.mu))
        return total


    def _get_term_ttf(self, term, field=_DEFAULT_FIELD):
        """Returns total term frequency for term."""
        hits = self.collection.baseline_retrieval(term, k=1, field=field)
        if len(hits) == 0:
            return 0

        doc = self.collection.get_document(hits[0])
        return doc.term_stats(term, field)["ttf"]

    def ordered_bigram_matches(
        self,
        query_terms: List[str],
        doc: Entity,
        documents: List[Entity],
    ) -> float:
        """Returns ordered bigram matches based on smoothed entity language
        model.

        Args:
          query_terms: List of query terms
          doc: Entity we wish to score
          documents: List of all entities in the collection

        Returns:
          Score for ordered bigram matches for document
        """
        # TODO
        score = 0.0
        lD = doc.length()
        terms = doc.terms()

        for i in range(len(query_terms) - 1):
            if query_terms[i] is None or query_terms[i+1] is None:
                continue

            c_qi_qj_e = terms.count((query_terms[i], query_terms[i+1]))  # Exact order count
            ttf_qi = self._get_term_ttf(query_terms[i])
            ttf_qj = self._get_term_ttf(query_terms[i+1])
            P_qi_qj = (ttf_qi * ttf_qj + 1) / (lD + self.mu)

            score += math.log(1 + (c_qi_qj_e / (self.mu * P_qi_qj)))
        return score

    def unordered_bigram_matches(
        self,
        query_terms: List[str],
        doc: Entity,
        documents: List[Entity],
    ) -> float:
        """Returns unordered bigram matches based on smoothed entity language
        model.

        Args:
          query_terms: List of query terms
          doc: Entity we wish to score
          documents: List of all entities in the collection

        Returns:
          Score for unordered bigram matches for document
        """
        # TODO
        score = 0.0
        lD = doc.length()
        terms = doc.terms()

        for i in range(len(query_terms) - 1):
            if query_terms[i] is None or query_terms[i+1] is None:
                continue

            c_qi_qj_e = sum(1 for j in range(i+1, min(i+self.window+1, len(query_terms)))
                            if terms[j] == query_terms[i+1] and terms[i] == query_terms[i])

            c_qj_qi_e = sum(1 for j in range(i+1, min(i+self.window+1, len(query_terms)))
                            if terms[j] == query_terms[i] and terms[i] == query_terms[i+1])

            ttf_qi = self._get_term_ttf(query_terms[i])
            ttf_qj = self._get_term_ttf(query_terms[i+1])

            P_qi_qj = (ttf_qi * ttf_qj + 1) / (lD + self.mu)

            score += math.log(1 + ((c_qi_qj_e + c_qj_qi_e) / (self.mu * P_qi_qj)))

        return score



class FSDMScorer(Scorer):
    def __init__(
        self,
        collection: ElasticsearchCollection,
        feature_weights=[0.85, 0.1, 0.05],
        mu: float = 100,
        window: int = 3,
        fields: List[str] = ["title", "body", "anchors"],
        field_weights: List[float] = [0.2, 0.7, 0.1],
    ):
        """Fielded version of an SDM scorer.

        Args:
          collection: Collection of documents. Needed to calculate document
            statistical information.
          feature_weights: Weights associated with each feature function
          mu: Smoothing parameter
          window: Window for unordered feature function.
          fields: A list of fields to use for the calculating the score
          field_weights: A list of weights to use for each field.
        """
        super().__init__(collection, feature_weights, mu, window)
        assert len(fields) == len(field_weights)
        self.fields = fields
        self.field_weights = field_weights

    def unigram_matches(self, query_terms: List[str], doc: Entity) -> float:
        """Returns unigram matches based on smoothed entity language model.

        Args:
          query_terms: List of query terms.
          doc: Entity for which we are calculating the score.

        Returns:
          Score for unigram matches for document
        """
        total = 0

        for term, freq in Counter(query_terms).items():
            inner_total = 0
            for field, weight in zip(self.fields, self.field_weights):
                l_e = doc.length(field)
                sum_ttf = doc.field_stats(field)["sum_ttf"]

                term_stats = doc.term_stats(term, field)
                if term_stats:
                    cqe = term_stats["term_freq"]
                    ttf = term_stats["ttf"]
                else:
                    cqe = 0
                    ttf = self._get_term_ttf(term, field)

                if ttf == 0:
                    continue

                PtTheta = (cqe + self.mu * ttf / sum_ttf) / (l_e + self.mu)
                inner_total += weight * PtTheta
            total += freq * math.log(inner_total) if inner_total else 0
        return total

    def ordered_bigram_matches(
        self, query_terms: List[str], doc: Entity, documents: List[Entity]
    ) -> float:
        """Returns ordered bigram matches based on smoothed entity language
        model.

        Args:
          query_terms: List of query terms
          doc: Entity we wish to score
          documents: List of all entities in the collection

        Returns:
          Score for ordered bigram matches for document
        """
        # TODO

    
        total = 0

    # Iterate through bigrams in the query
        for i in range(len(query_terms) - 1):
            q_i, q_i1 = query_terms[i], query_terms[i+1]

            inner_total = 0

            for field, weight in zip(self.fields, self.field_weights):
                l_e = doc.length(field)
                bigram_count = doc.bigram_count(q_i, q_i1, field)
                sum_bigram_ttf = self._get_bigram_ttf(q_i, q_i1, field, documents)

                P = (bigram_count + self.mu * sum_bigram_ttf) / (l_e + self.mu)
                inner_total += weight * P

            total += math.log(inner_total) if inner_total else 0

        return total

        

    def unordered_bigram_matches(
        self, query_terms: List[str], doc: Entity, documents: List[Entity]
    ) -> float:
        """Returns unordered bigram matches based on smoothed entity language
        model.

        Args:
          query_terms: List of query terms
          doc: Entity we wish to score
          documents: List of all entities in the collection

        Returns:
          Score for unordered bigram matches for document
        """
        # TODO
        total = 0

    # Iterate through all possible bigrams in the query within a window
        for i in range(len(query_terms)):
            for j in range(i+1, min(i+self.window, len(query_terms))):
                q_i, q_j = query_terms[i], query_terms[j]

                inner_total = 0

                for field, weight in zip(self.fields, self.field_weights):
                    l_e = doc.length(field)
                    cooccur_count = doc.cooccur_count(q_i, q_j, field)
                    sum_cooccur_ttf = self._get_cooccur_ttf(q_i, q_j, field, documents)

                    P = (cooccur_count + self.mu * sum_cooccur_ttf) / (l_e + self.mu)
                    inner_total += weight * P

                total += math.log(inner_total) if inner_total else 0

        return total
