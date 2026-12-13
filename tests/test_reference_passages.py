from grader.reference_passages import reference_blocks, selected_passages


def test_keeps_source_lines_including_blank_lines_and_final_whitespace():
    source = '  First line.  \r\n\r\nSecond line\nThird line\u2028  '
    assert reference_blocks(source) == [
        '  First line.  \r\n', '\r\n', 'Second line\n', 'Third line\u2028', '  ',
    ]
    assert reference_blocks('') == []
    assert reference_blocks(' \t\n') == [' \t\n']


def test_long_line_prefers_a_sentence_boundary_then_splits_at_word_boundaries():
    first_sentence = 'A ' + 'woven pattern ' * 20 + 'ends here.'
    remainder = ' '.join(['stripes'] * 120) + '\n'
    source = first_sentence + ' ' + remainder
    blocks = reference_blocks(source)
    assert blocks[0] == first_sentence
    assert ''.join(blocks) == source
    assert all(0 < len(block) <= 500 for block in blocks)
    assert all(block.endswith(' ') for block in blocks[1:-1])


def test_hard_splits_and_size_limit_preserve_unicode_and_crlf():
    for source in ['É' * 1005, '紙' * 499 + '\r\n', 'a' * 500 + '\r\n', 'x' * 500]:
        blocks = reference_blocks(source)
        assert ''.join(blocks) == source
        assert all(0 < len(block) <= 500 for block in blocks)
        assert all(not block.endswith('\r') for block in blocks)
    assert reference_blocks('x' * 501) == ['x' * 500, 'x']


def test_selection_preserves_model_order_and_verbatim_text_and_skips_blank_blocks():
    blocks = reference_blocks(' First.  \r\n\t\nThird.\n')
    assert selected_passages(blocks, {'passage_ids': [3, 2, 1]}) == ['Third.\n', ' First.  \r\n']
    assert selected_passages(blocks, {'passage_ids': []}) == []
    assert selected_passages(blocks, {'passage_ids': [2]}) == []


def test_rejects_entire_malformed_selection():
    blocks = reference_blocks('first\nsecond\nthird\nfourth')
    invalid = [
        None, [], {}, '1', {'passage_ids': 1}, {'passage_ids': [1], 'reason': 'extra'},
        {'passage_ids': [1, 1]}, {'passage_ids': [1, 2, 3, 4]},
        {'passage_ids': [1, 0]}, {'passage_ids': [-1]}, {'passage_ids': [5]},
        {'passage_ids': [True]}, {'passage_ids': ['2']}, {'passage_ids': [1.0]},
        {'passage_ids': [None]}, {'passage_ids': [[]]}, {'passage_ids': {}},
    ]
    for payload in invalid:
        assert selected_passages(blocks, payload) == []
    assert selected_passages([], {'passage_ids': [1]}) == []
