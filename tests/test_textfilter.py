from modules.text_filter import split_matches


def test_split():
    ocr = [{"box": [[0, 0], [100, 0], [100, 20], [0, 20]]}]
    both = ((10, 10), (80, 10))
    one = ((10, 10), (300, 300))
    assert split_matches([both, one], ocr) == ([one], [both])
