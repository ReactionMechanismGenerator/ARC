"""
Bounds on every reply: list pages, log lines, line length, and a byte cap on the whole reply.
"""

import json

MAX_REPLY_BYTES = 64_000
MAX_LOG_LINES = 200
DEFAULT_LOG_LINES = 50
MAX_LINE_CHARS = 2_000
MAX_PAGE = 50
DEFAULT_PAGE = 20
MAX_ERRORS = 50
MAX_CUT_PASSES = 8
CUT_MARKER = ' [cut by the byte cap]'
REMOVED_MARKER = '[removed by the byte cap]'
RESERVED_KEYS = ('truncated', 'truncated_reason')


def reply_size(reply: dict) -> int:
    """
    Get the size of a reply as the JSON the server sends.

    Args:
        reply (dict): The reply.

    Returns:
        int: The size in bytes.
    """
    return len(json.dumps(reply, default=str).encode('utf-8'))


def cut_text(text: str, max_bytes: int = MAX_REPLY_BYTES) -> str:
    """
    Cut a text so that its JSON form fits the byte cap, with a marker that says how much was dropped.

    Args:
        text (str): The text, such as an error message.
        max_bytes (int, optional): The byte cap.

    Returns:
        str: The text unchanged if it fits; otherwise its longest fitting prefix and the marker.
    """
    def size(value: str) -> int:
        return len(json.dumps(value).encode('utf-8'))

    if size(text) <= max_bytes:
        return text
    total = len(text.encode('utf-8'))

    def candidate(length: int) -> str:
        dropped = total - len(text[:length].encode('utf-8'))
        return text[:length] + f' [error text cut: {dropped} bytes dropped by the byte cap]'

    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if size(candidate(mid)) <= max_bytes:
            low = mid
        else:
            high = mid - 1
    while low > 0 and size(candidate(low)) > max_bytes:
        low -= 1
    return candidate(low)


def clamp(value: int, low: int, high: int) -> tuple[int, bool]:
    """
    Clamp a requested number into a range.

    Args:
        value (int): The requested number.
        low (int): The smallest allowed value.
        high (int): The largest allowed value.

    Returns:
        tuple[int, bool]: The clamped value, and whether it differs from the request.
    """
    clamped = max(low, min(high, value))
    return clamped, clamped != value


def page(items: list, offset: int, limit: int) -> tuple[list, dict]:
    """
    Take one page of a list.

    Args:
        items (list): The full list.
        offset (int): The index of the first item to return.
        limit (int): The requested page size, clamped to 1..MAX_PAGE.

    Returns:
        tuple[list, dict]: The page, and its metadata (total, offset, limit, next_offset, notes).
    """
    notes = []
    offset, offset_changed = clamp(offset, 0, max(len(items), 0))
    if offset_changed:
        notes.append(f'offset clamped to {offset}')
    limit, limit_changed = clamp(limit, 1, MAX_PAGE)
    if limit_changed:
        notes.append(f'limit clamped to {limit} (allowed 1-{MAX_PAGE})')
    chunk = items[offset:offset + limit]
    end = offset + len(chunk)
    meta = {'total': len(items), 'offset': offset, 'limit': limit,
            'next_offset': end if end < len(items) else None}
    if notes:
        meta['notes'] = notes
    return chunk, meta


def cut_line(line: str) -> tuple[str, bool]:
    """
    Cut one text line to MAX_LINE_CHARS.

    Args:
        line (str): The line.

    Returns:
        tuple[str, bool]: The line, and whether it was cut.
    """
    if len(line) <= MAX_LINE_CHARS:
        return line, False
    return line[:MAX_LINE_CHARS] + ' [line cut]', True


def longest_fitting_prefix(reply: dict, key: str, text: str, max_bytes: int) -> int | None:
    """
    Find the longest prefix of a text that keeps the reply within the cap when it replaces one value.

    The reply is measured with the cut value in it, so the JSON escapes of the prefix count.

    Args:
        reply (dict): The reply. ``reply[key]`` is left set to the fitting prefix, if any.
        key (str): The key whose value is replaced.
        text (str): The text to cut.
        max_bytes (int): The byte cap.

    Returns:
        int | None: The prefix length, or None when even an empty prefix does not fit.
    """
    def fits(length: int) -> bool:
        reply[key] = text[:length] + CUT_MARKER
        return reply_size(reply) <= max_bytes

    if not fits(0):
        return None
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if fits(mid):
            low = mid
        else:
            high = mid - 1
    fits(low)
    return low


def join_reasons(reasons: list[str]) -> str:
    """
    Join truncation reasons into one text.

    Args:
        reasons (list[str]): The reasons, in the order they arose.

    Returns:
        str: The joined reasons, or a generic reason if there are none.
    """
    return '; '.join(reasons) or 'cut by the byte cap'


def shorten_list(reply: dict, list_key: str, kept: int, drop_from: str, reasons: list[str],
                 count_key: str | None = None, earlier_key: str | None = None,
                 page_key: str | None = None) -> dict:
    """
    Build the reply with ``reply[list_key]`` shortened to ``kept`` items, and the fields that describe it.

    Args:
        reply (dict): The reply. It is not changed.
        list_key (str): The key of the list.
        kept (int): How many items to keep.
        drop_from (str): ``'end'`` to keep the first items, ``'start'`` to keep the last ones.
        reasons (list[str]): The truncation reasons so far; the drop reason is added after them.
        count_key (str, optional): A key that holds the number of items returned.
        earlier_key (str, optional): A key that says whether earlier items exist (for ``'start'``).
        page_key (str, optional): A key whose mapping holds the page cursor (``offset``,
            ``next_offset``); without it the cursor is read from the reply itself.

    Returns:
        dict: The shortened reply, marked truncated with all reasons.
    """
    items = reply[list_key]
    dropped = len(items) - kept
    where = ', from the start' if drop_from == 'start' else ''
    view = {**reply, list_key: items[dropped:] if drop_from == 'start' else items[:kept], 'truncated': True,
            'truncated_reason': join_reasons(reasons + [f'{list_key}: {dropped} of {len(items)} items dropped '
                                                        f'by the byte cap{where}'])}
    cursor = reply.get(page_key) if page_key is not None else reply
    if drop_from == 'end' and isinstance(cursor, dict) and 'next_offset' in cursor \
            and isinstance(cursor.get('offset'), int):
        fixed = cursor['offset'] + kept
        if page_key is None:
            view['next_offset'] = fixed
        else:
            view[page_key] = {**cursor, 'next_offset': fixed}
    if count_key is not None and count_key in reply:
        view[count_key] = kept
    if earlier_key is not None and drop_from == 'start':
        view[earlier_key] = True
    return view


def fit_reply(reply: dict, list_key: str | None = None, max_bytes: int = MAX_REPLY_BYTES,
              drop_from: str = 'end', count_key: str | None = None, earlier_key: str | None = None,
              cut_last: tuple[str, ...] = (), page_key: str | None = None) -> dict:
    """
    Make a reply fit the byte cap, and mark it when anything was cut.

    A ``truncated_reason`` the caller set before is kept, and the cap's own reasons follow it; the
    reply is measured with every reason in it, so nothing needs to be written after this call.

    Items are dropped from ``reply[list_key]`` until the reply fits: from the end, or from the
    start for a list whose newest items come last. If the reply still does not fit (one item alone
    is too big, or there is no list), the largest remaining value, keys in ``cut_last`` after all
    others, is replaced by its JSON text, cut so that the reply with the cut text in it fits; at
    most MAX_CUT_PASSES values are cut. If the reply is still too big after that, all its values
    are removed and only the truncation marks stay.

    Args:
        reply (dict): The reply. A ``truncated`` key is added if absent.
        list_key (str, optional): The key of the list that may be shortened.
        max_bytes (int, optional): The byte cap.
        drop_from (str, optional): ``'end'`` (default) or ``'start'``: which end of the list to drop.
        count_key (str, optional): A key holding the number of list items, kept true to what is returned.
        earlier_key (str, optional): A key saying earlier items exist, set when items are dropped from the start.
        cut_last (tuple[str, ...], optional): Keys to cut only when no other value is left to cut.
        page_key (str, optional): A key whose mapping holds the cursor of ``reply[list_key]``
            (``offset``, ``next_offset``); kept true when items are dropped, and cut last.

    Returns:
        dict: The reply, within the cap.
    """
    reply.setdefault('truncated', False)
    if reply_size(reply) <= max_bytes:
        return reply
    reasons = [reply['truncated_reason']] if reply.get('truncated') and reply.get('truncated_reason') else []
    caller_reasons = list(reasons)
    items = reply.get(list_key) if list_key else None
    if isinstance(items, list) and items:
        def view(kept: int) -> dict:
            return shorten_list(reply, list_key, kept, drop_from, reasons, count_key, earlier_key, page_key)

        low, high = 1, len(items)
        while low < high:
            mid = (low + high + 1) // 2
            if reply_size(view(mid)) <= max_bytes:
                low = mid
            else:
                high = mid - 1
        if low < len(items):
            shortened = view(low)
            reasons = [shortened['truncated_reason']]
            reply.update(shortened)
    reply['truncated'] = True
    if page_key is not None:
        cut_last = (*cut_last, page_key)
    cut_keys = set()
    for _ in range(MAX_CUT_PASSES):
        reply['truncated_reason'] = join_reasons(reasons)
        if reply_size(reply) <= max_bytes:
            break
        candidates = [(k, v) for k, v in reply.items() if k not in RESERVED_KEYS and k not in cut_keys]
        if not candidates:
            break
        key, value = max(candidates, key=lambda kv: (kv[0] not in cut_last, reply_size({'v': kv[1]})))
        cut_keys.add(key)
        reasons.append(f'{key}: replaced by its JSON text, cut to fit the byte cap')
        reply['truncated_reason'] = join_reasons(reasons)
        if longest_fitting_prefix(reply, key, json.dumps(value, default=str), max_bytes) is None:
            reply[key] = REMOVED_MARKER
            reasons[-1] = f'{key}: removed by the byte cap'
    reply['truncated_reason'] = join_reasons(reasons)
    if reply_size(reply) > max_bytes:
        removed = len([k for k in reply if k not in RESERVED_KEYS])
        reply.clear()
        reply.update(truncated=True,
                     truncated_reason=join_reasons(caller_reasons + [f'the reply was over the byte cap after '
                                                                     f'{MAX_CUT_PASSES} cuts; all {removed} of '
                                                                     f'its values were removed']))
    return reply
