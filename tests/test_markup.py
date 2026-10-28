from synthetic_handwriting.markup import parse


def word_texts(line):
    return ["".join(c for c, _ in w["chars"]) for w in line]


def test_ground_truth_texts():
    letter = parse("I want a {dinosor|dinosaur}, a ~~ship~~ station\n\nLove, Leo")
    assert letter.transcription == "I want a dinosor, a station\n\nLove, Leo"
    assert letter.transcription_with_deletions == "I want a dinosor, a ~~ship~~ station\n\nLove, Leo"
    assert letter.intended_text == "I want a dinosaur, a station\n\nLove, Leo"
    assert letter.spelling_errors == [{"written": "dinosor", "intended": "dinosaur"}]


def test_words_keep_attached_punctuation_and_crossing():
    letter = parse("a {exept|except}, ~~ship~~ b")
    line = letter.lines[0]
    assert word_texts(line) == ["a", "exept,", "ship", "b"]
    assert all(crossed for _, crossed in line[2]["chars"])
    assert not any(crossed for _, crossed in line[1]["chars"])


def test_multiword_crossing_splits_into_crossed_words():
    line = parse("x ~~big red~~ y").lines[0]
    assert word_texts(line) == ["x", "big", "red", "y"]
    assert [w["chars"][0][1] for w in line] == [False, True, True, False]


def test_chinese_is_split_per_character_without_spaces():
    line = parse("我想要 Lego").lines[0]
    assert word_texts(line) == ["我", "想", "要", "Lego"]
    assert [w["space_after"] for w in line] == [False, False, True, False]


def test_blank_lines_are_kept():
    assert [len(l) for l in parse("a\n\nb").lines] == [1, 0, 1]
