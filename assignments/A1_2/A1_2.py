from typing import List


def get_confusion_matrix(
    actual: List[int], predicted: List[int]
) -> List[List[int]]:
    """Computes confusion matrix from lists of actual or predicted labels.

    Args:
        actual: List of integers (0 or 1) representing the actual classes of
            some instances.
        predicted: List of integers (0 or 1) representing the predicted classes
            of the corresponding instances.

    Returns:
        List of two lists of length 2 each, representing the confusion matrix.
    """
    # TODO
    confusion_matrix = [[0, 0], [0, 0]]
    
    for i in range(len(actual)):
        if actual[i] == 1:
            if predicted[i] == 1:
                confusion_matrix[1][1] += 1  # TP
            else:
                confusion_matrix[1][0] += 1  # FN
        else:
            if predicted[i] == 1:
                confusion_matrix[0][1] += 1  # FP
            else:
                confusion_matrix[0][0] += 1  # TN
    
    return confusion_matrix

def accuracy(actual: List[int], predicted: List[int]) -> float:
    """Computes the accuracy from lists of actual or predicted labels.

    Args:
        actual: List of integers (0 or 1) representing the actual classes of
            some instances.
        predicted: List of integers (0 or 1) representing the predicted classes
            of the corresponding instances.

    Returns:
        Accuracy as a float.
    """
    # TODO
    confusion_matrix = get_confusion_matrix(actual, predicted)
    tn, fp, fn, tp = confusion_matrix[0][0], confusion_matrix[0][1], confusion_matrix[1][0], confusion_matrix[1][1]
    return (tp + tn) / (tp + tn + fp + fn)


def precision(actual: List[int], predicted: List[int]) -> float:
    """Computes the precision from lists of actual or predicted labels.

    Args:
        actual: List of integers (0 or 1) representing the actual classes of
            some instances.
        predicted: List of integers (0 or 1) representing the predicted classes
            of the corresponding instances.

    Returns:
        Precision as a float.
    """
    # TODO
    confusion_matrix = get_confusion_matrix(actual, predicted)
    tp, fp = confusion_matrix[1][1], confusion_matrix[0][1]
    return tp / (tp + fp)


def recall(actual: List[int], predicted: List[int]) -> float:
    """Computes the recall from lists of actual or predicted labels.

    Args:
        actual: List of integers (0 or 1) representing the actual classes of
            some instances.
        predicted: List of integers (0 or 1) representing the predicted classes
            of the corresponding instances.

    Returns:
        Recall as a float.
    """
    # TODO
    confusion_matrix = get_confusion_matrix(actual, predicted)
    tp, fn = confusion_matrix[1][1], confusion_matrix[1][0]
    return tp / (tp + fn)

def f1(actual: List[int], predicted: List[int]) -> float:
    """Computes the F1-score from lists of actual or predicted labels.

    Args:
        actual: List of integers (0 or 1) representing the actual classes of
            some instances.
        predicted: List of integers (0 or 1) representing the predicted classes
            of the corresponding instances.

    Returns:
        float of harmonic mean of precision and recall.
    """
    # TODO
    precision_score = precision(actual, predicted)
    recall_score = recall(actual, predicted)
    return 2 * (precision_score * recall_score) / (precision_score + recall_score)


def false_positive_rate(actual: List[int], predicted: List[int]) -> float:
    """Computes the false positive rate from lists of actual or predicted
        labels.

    Args:
        actual: List of integers (0 or 1) representing the actual classes of
            some instances.
        predicted: List of integers (0 or 1) representing the predicted classes
            of the corresponding instances.

    Returns:
        float of number of instances incorrectly classified as positive divided
            by number of actually negative instances.
    """
    # TODO
    confusion_matrix = get_confusion_matrix(actual, predicted)
    fp, tn = confusion_matrix[0][1], confusion_matrix[0][0]
    return fp / (fp + tn)


def false_negative_rate(actual: List[int], predicted: List[int]) -> float:
    """Computes the false negative rate from lists of actual or predicted
        labels.

    Args:
        actual: List of integers (0 or 1) representing the actual classes of
            some instances.
        predicted: List of integers (0 or 1) representing the predicted classes
            of the corresponding instances.

    Returns:
        float of number of instances incorrectly classified as negative divided
            by number of actually positive instances.
    """
    # TODO
    confusion_matrix = get_confusion_matrix(actual, predicted)
    fn, tp = confusion_matrix[1][0], confusion_matrix[1][1]
    return fn / (fn + tp)


from typing import List
import pytest


actual_data = [1, 1, 0, 1, 1, 1, 0, 0, 1, 1]
predicted_data = [0, 1, 0, 1, 0, 1, 0, 1, 0, 0]

def test_get_confusion_matrix():
    """This test is 0.3 points."""
    assert get_confusion_matrix(actual_data, predicted_data) == [
        [2, 1],
        [4, 3],
    ]

def test_accuracy():
    """This test is 0.2 points."""
    assert accuracy(actual_data, predicted_data) == 1 / 2


def test_precision():
    """This test is 0.2 points."""
    assert precision(actual_data, predicted_data) == 3 / 4

def test_recall():
    """This test is 0.2 points."""
    assert recall(actual_data, predicted_data) == 3 / 7

def test_f1():
    """This test is 0.2 points."""
    assert f1(actual_data, predicted_data) == pytest.approx(6 / 11)

def test_false_positive_rate():
    """This test is 0.2 points."""
    assert false_positive_rate(actual_data, predicted_data) == 1 / 3

def test_false_negative_rate():
    """This test is 0.2 points."""
    assert false_negative_rate(actual_data, predicted_data) == 4 / 7

test_get_confusion_matrix()
test_accuracy()
test_precision()
test_recall()
test_f1()
test_false_positive_rate()
test_false_negative_rate()
