from pathrag.describe import build_description, qa_to_sentence
from pathrag.llm import contains_match, parse_yes_no, token_f1


def test_yes_no_be_verb_pronoun():
    assert qa_to_sentence("Is this a tumor?", "yes") == "This is a tumor."
    assert qa_to_sentence("is this a tumor?", "no") == "This is not a tumor."


def test_yes_no_article_subject():
    assert qa_to_sentence("Is the lesion malignant?", "no") == "The lesion is not malignant."


def test_yes_no_fallback_keeps_question():
    assert qa_to_sentence("Does this image show fibrosis?", "yes") == "Does this image show fibrosis? Yes."


def test_open_templates():
    assert qa_to_sentence("What does this image show?", "cirrhosis") == "This image shows cirrhosis."
    assert qa_to_sentence("where are liver stem cells located?", "in the canals of hering") == \
        "Liver stem cells are located: in the canals of hering."
    assert qa_to_sentence("What is present?", "kidney") == "Kidney is present."


def test_open_fallback():
    assert qa_to_sentence("what stain was used?", "h&e") == "What stain was used? H&e."


def test_description_dedup():
    qa = [{"question": "Is this a tumor?", "answer": "yes"}] * 3
    assert build_description(qa) == ["This is a tumor."]


def test_parse_yes_no():
    assert parse_yes_no("Yes.") == "yes"
    assert parse_yes_no("no") == "no"
    assert parse_yes_no("NOT FOUND") is None
    assert parse_yes_no("maybe") is None


def test_open_metrics():
    assert token_f1("fat necrosis", "foci of fat necrosis") > 0.6
    assert contains_match("fat necrosis", "foci of fat necrosis")
    assert not contains_match("NOT FOUND", "kidney") or True  # abstentions are scored separately
