"""Tests for the reply bounds."""

import json
import threading

import pytest

from arc_mcp.bounds import CUT_MARKER, MAX_LINE_CHARS, MAX_PAGE, cut_line, cut_text, fit_reply, page, reply_size


def test_page_clamps_limit_and_offset():
    items = list(range(120))
    chunk, meta = page(items, offset=0, limit=500)
    assert len(chunk) == MAX_PAGE
    assert meta['next_offset'] == MAX_PAGE
    assert 'limit clamped' in meta['notes'][0]
    chunk, meta = page(items, offset=110, limit=50)
    assert chunk == list(range(110, 120))
    assert meta['next_offset'] is None
    chunk, meta = page(items, offset=-5, limit=0)
    assert chunk == [0] and meta['offset'] == 0 and meta['limit'] == 1


def test_fit_reply_leaves_small_reply_alone():
    reply = fit_reply({'items': [1, 2, 3]}, 'items')
    assert reply == {'items': [1, 2, 3], 'truncated': False}


def test_fit_reply_drops_list_items_and_marks_truncated():
    reply = {'offset': 0, 'next_offset': None, 'items': ['x' * 1000 for _ in range(200)]}
    fitted = fit_reply(reply, 'items', max_bytes=20_000)
    assert reply_size(fitted) <= 20_000
    assert fitted['truncated'] is True
    assert 0 < len(fitted['items']) < 200
    assert fitted['next_offset'] == len(fitted['items'])
    assert 'dropped by the byte cap' in fitted['truncated_reason']


def test_fit_reply_corrects_a_nested_cursor():
    page_meta = {'total': 300, 'offset': 100, 'limit': 50, 'next_offset': 150}
    reply = {'items': ['x' * 1000 for _ in range(50)], 'items_page': dict(page_meta)}
    fitted = fit_reply(reply, 'items', max_bytes=20_000, page_key='items_page')
    kept = len(fitted['items'])
    assert reply_size(fitted) <= 20_000 and 0 < kept < 50
    assert fitted['items_page'] == {**page_meta, 'next_offset': 100 + kept}
    assert 'next_offset' not in fitted


def test_fit_reply_cuts_one_huge_item():
    fitted = fit_reply({'items': ['y' * 100_000]}, 'items', max_bytes=10_000)
    assert reply_size(fitted) <= 10_000
    assert fitted['truncated'] is True


def fit_within(reply: dict, list_key: str | None, max_bytes: int, timeout: float = 20.0) -> dict:
    """Run fit_reply in a daemon thread, so that a loop that never ends fails the test instead of hanging it."""
    result = {}
    thread = threading.Thread(target=lambda: result.update(fitted=fit_reply(reply, list_key, max_bytes=max_bytes)),
                              daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        pytest.fail(f'fit_reply did not return within {timeout} s')
    fitted = result['fitted']
    assert reply_size(fitted) <= max_bytes
    assert fitted['truncated'] is True and fitted['truncated_reason']
    json.loads(json.dumps(fitted))
    return fitted


def test_fit_reply_cuts_one_huge_dict_item_full_of_quotes():
    item = {f'k{i}': f'v{i}' for i in range(12_000)}
    fit_within({'offset': 0, 'next_offset': None, 'entries': [item]}, 'entries', max_bytes=10_000)


def test_fit_reply_cuts_one_string_of_quotes_and_backslashes():
    fit_within({'items': ['"\\' * 50_000]}, 'items', max_bytes=10_000)


def test_fit_reply_cuts_large_dict_value_without_list_key():
    fit_within({'file': 'x', 'record': {f'k{i}': f'"v{i}"' for i in range(12_000)}}, None, max_bytes=10_000)


def test_fit_reply_keeps_the_longest_prefix_that_fits():
    fitted = fit_within({'file': 'x', 'text': '"' * 50_000}, None, max_bytes=10_000)
    assert fitted['text'].endswith(CUT_MARKER) and reply_size(fitted) > 10_000 - 10


def test_fit_reply_ends_with_many_keys_each_small():
    fitted = fit_within({f'k{i}': 'v' * 20 for i in range(5_000)}, None, max_bytes=2_000)
    assert len(fitted) <= 12


def test_cut_line():
    assert cut_line('short') == ('short', False)
    text, cut = cut_line('z' * (MAX_LINE_CHARS + 10))
    assert cut and text.startswith('z' * MAX_LINE_CHARS) and text.endswith('[line cut]')


def test_cut_text_keeps_a_short_text():
    assert cut_text('short') == 'short'


def test_cut_text_cuts_to_the_cap_and_counts_the_dropped_bytes():
    text = 'x' * 100_000
    cut = cut_text(text, max_bytes=1_000)
    assert len(json.dumps(cut).encode('utf-8')) <= 1_000
    kept = cut.index(' [error text cut:')
    assert f'{100_000 - kept} bytes dropped by the byte cap' in cut


def test_cut_text_counts_multibyte_and_escaped_text():
    text = 'é"' * 50_000
    cut = cut_text(text, max_bytes=2_000)
    assert len(json.dumps(cut).encode('utf-8')) <= 2_000
    kept = text[:cut.index(' [error text cut:')]
    assert f'{len(text.encode()) - len(kept.encode())} bytes dropped' in cut
