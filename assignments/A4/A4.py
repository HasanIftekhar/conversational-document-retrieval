from typing import List, Optional, Set, Tuple

PREFIX = "##"
UNKNOWN = "<unk>"


def initialize_vocabulary(word_corpus: List[str]) -> Set[str]:
    """Initializes the vocabulary with characters present in the corpus.

    Args:
        word_corpus: Corpus of words.

    Returns:
        Initial vocabulary.
    """
    # TODO
    vocabulary = set()
    for word in word_corpus:
        for index, character in enumerate(word):
            if index == 0:
                vocabulary.add(character)
            else:
                vocabulary.add(PREFIX + character)
    return vocabulary


def tokenize(word: str, vocabulary: Set[str]) -> List[str]:
    """Tokenizes a word using the vocabulary.

    The tokenizer splits the word using the longest possible tokens in the
    vocabulary. For example, if the word is "surfing", and the vocabulary
    contains the tokens "sur", "surf", and "ing", then the tokenizer will
    return ["surf", "##ing"].
    Returns <unk> token if the word cannot be fully tokenized.

    Args:
        word: Word to tokenize.
        vocabulary: Vocabulary.

    Returns:
        List of tokens.
    """
    word = word.lower()
    tokens = []
    while word.lstrip(PREFIX):
        for i in range(len(word)):
            if word[: len(word) - i] in vocabulary:
                tokens.append(word[: len(word) - i])
                word = PREFIX + word[len(word) - i :]
                break
        else:
            return [UNKNOWN]
    return tokens


def score(
    pair_freq: int, subword_token1_freq: int, subword_token2_freq: int
) -> float:
    """Calculates the score for merging two subword tokens.

    Args:
        pair_freq: Frequency of the pair.
        subword_token1_freq: Frequency of the first subword token.
        subword_token2_freq: Frequency of the second subword token.

    Returns:
        Score.
    """
    return pair_freq / (subword_token1_freq * subword_token2_freq)


def get_new_subword_token(
    data: List[Tuple[List[str], int]], vocabulary: Set[str]
) -> Tuple[str, float]:
    """Finds the new subword token to add to the vocabulary.

    The new subword token is the pair of tokens that maximizes the score. In
    case of ties, the pair that appears first in the vocabulary is chosen.

    Args:
        data: List of tokenized words and their frequencies.
        vocabulary: Vocabulary.

    Returns:
        New subword token and its score.
    """
    # TODO
    pair_counts = {}  

    for word, frequency in data:
        for i in range(len(word) - 1):
            subword = word[i] + " "+word[i + 1]
            if subword not in pair_counts:
                pair_counts[subword] = 1*frequency
            else:
                pair_counts[subword] += 1*frequency

    pair_scores={}
    for subword, count in pair_counts.items():
        words_split= subword.split()
        score=0
    
        count_word1=0

        
        for word, frequency in data:
            for i in range(len(word)):
                if words_split[0]==word[i]:
                    count_word1+=1*frequency

        count_word2=0
        for word, frequency in data:
            for i in range(len(word)):
                
                if words_split[1]==word[i]:
                    count_word2+=1*frequency            

        score=count/(count_word1*count_word2*1.0)
        
        pair_scores[subword]=score
        
    max_key = max( pair_scores, key=pair_scores.get)
    highest_value =  pair_scores[max_key]
    
    if max_key.count("#")==4:
        max_key="##"+max_key.replace("#", "").replace(" ","")
    else:
        max_key=max_key.replace("#", "").replace(" ","")
    
    return (max_key,highest_value)

def train(
    word_corpus: List[Tuple[str, int]],
    vocabulary: Set[str],
    num_iterations: Optional[int] = 4,
    max_vocab_size: Optional[int] = None,
) -> Set[str]:
    """Executes the WordPiece training algorithm.

    The algorithm iteratively merges subword tokens to create new ones. It stops
    when the number of iterations is reached or when the vocabulary reaches
    the maximum size.

    Args:
        word_corpus: Corpus of words and their frequencies.
        vocabulary: Vocabulary.
        num_iterations: Number of iterations to train the vocabulary. Defaults
            to 4.
        max_vocab_size: Maximum size of the vocabulary. Defaults to None.

    Returns:
        Vocabulary.
    """
    # TODO
    for iteration in range(num_iterations):
        
        if max_vocab_size is not None and len(vocabulary) >= max_vocab_size: # maximum vocabulary size
            break
        tokenized_corpus = [(tokenize(word, vocabulary), freq) for word, freq in word_corpus]
        new_subword_token, _ = get_new_subword_token(tokenized_corpus, vocabulary)
        vocabulary.add(new_subword_token)
    return vocabulary


def tokenize_corpus(
    corpus: List[Tuple[str, int]], vocabulary: Set[str]
) -> List[Tuple[List[str], int]]:
    """Tokenizes the corpus using the vocabulary.

    Args:
        corpus: Corpus of words and their frequencies.
        vocabulary: Vocabulary.

    Returns:
        List of tokenized words and their frequencies.
    """
    # TODO
    tokenized_corpus = []
    for word, freq in corpus:
        tokens = tokenize(word, vocabulary)
        tokenized_corpus.append((tokens, freq))
    return tokenized_corpus
