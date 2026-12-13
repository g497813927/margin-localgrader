"""Exact local source choices for advisory explanations, without inference."""
from copy import deepcopy

import pytest

from grader.quote_evidence import constrain_evidence


@pytest.fixture
def schema():
    return {"type": "object", "additionalProperties": False, "properties": {
        "evidence": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
        "explanation": {"type": "string", "maxLength": 3000},
        "best_fit_level_id": {"anyOf": [{"type": "string", "enum": ["full", "partial"]}, {"type": "null"}]},
    }, "required": ["evidence", "explanation", "best_fit_level_id"]}


def test_unicode_punctuation_tabs_and_crlf_remain_exact_source_excerpts(schema):
    text = 'Workers’ “choice”\twas limited.\r\nCafe\u0301 is distinct from Café.\r\n日本語の行\r\nThe last line'
    original_text, original_schema = text, deepcopy(schema)
    result = constrain_evidence(schema, text)
    quotes = result["properties"]["evidence"]["items"]["enum"]
    assert quotes == [
        'Workers’ “choice”\twas limited.', 'Cafe\u0301 is distinct from Café.', '日本語の行', 'The last line',
    ]
    assert all(quote in text for quote in quotes)
    assert "Workers' choice was limited." not in quotes
    assert 'Café is distinct from Café.' not in quotes
    assert text == original_text and schema == original_schema
    assert result["properties"]["explanation"] == schema["properties"]["explanation"]
    assert result["properties"]["best_fit_level_id"] == schema["properties"]["best_fit_level_id"]
    result["properties"]["explanation"]["maxLength"] = 10
    assert schema == original_schema


@pytest.mark.parametrize("separator,parts", [
    ("", ["先记下温度。", "阳光下更热吗？", "是的！", "“树荫里凉快。”"]),
    ("", ["「気温を測った。」", "結果は？", "涼しかった！", "半角の句点｡", "末尾"]),
    ("", ["한낮의 온도는 25.5도였다。", "차이가 있었나요？！", "後で再測定。"]),
    (" ", ["A decimal is 2.5.", "“A second sentence.”", "Last line"]),
])
def test_mixed_sentence_boundaries_preserve_exact_quotes(schema, separator, parts):
    text = separator.join(parts)
    result = constrain_evidence(schema, text)
    assert result["properties"]["evidence"]["items"]["enum"] == parts


def test_choices_deduplicate_exact_excerpts_without_merging_distinct_spellings(schema):
    result = constrain_evidence(schema, 'Same evidence.\nSame evidence.\r\nCafé. Cafe\u0301. same evidence.')
    assert result["properties"]["evidence"]["items"]["enum"] == [
        'Same evidence.', 'Café.', 'Cafe\u0301.', 'same evidence.',
    ]
    assert result["properties"]["evidence"]["maxItems"] == 4


def test_choices_include_final_sentences_of_long_documents_without_sampling(schema):
    sentences = [f'Unique source sentence {index}.' for index in range(1200)] + ['FINAL SOURCE SENTENCE.']
    text = '\n'.join(sentences)
    result = constrain_evidence(schema, text)
    assert result["properties"]["evidence"]["items"]["enum"] == sentences
    assert text.endswith('FINAL SOURCE SENTENCE.')


def test_overlong_sentence_is_excluded_but_boundary_and_source_are_preserved(schema):
    boundary, overlong = 'b' * 799 + '.', 'x' * 800 + '.'
    text = f'Short opening.\n{overlong}\n{boundary}\nFinal evidence.'
    original = text
    result = constrain_evidence(schema, text)
    assert result["properties"]["evidence"]["items"]["enum"] == ['Short opening.', boundary, 'Final evidence.']
    assert text == original and overlong in text


@pytest.mark.parametrize('text', ['', ' \t\r\n ', 'x' * 801])
def test_no_quotable_excerpt_requires_empty_evidence_without_rewriting_source(schema, text):
    original = text
    result = constrain_evidence(schema, text)
    assert result["properties"]["evidence"]["maxItems"] == 0
    assert "enum" not in result["properties"]["evidence"]["items"]
    assert text == original and schema["properties"]["evidence"]["maxItems"] == 4
