from __future__ import annotations

import re

# Unicode-aware enough for mixed English/Chinese notes without a heavyweight NLP dependency.
# ASCII words/numbers are kept whole; each CJK ideograph is indexed as an individual token.
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does for from had has have he her hers
    him his how i if in into is it its may me might more most my no not of on only or our ours out
    over she should so some such than that the their theirs them then there these they this those
    to too under up us very was we were what when where which while who why will with would you
    your yours about after all also any because before between both each few just like make many
    much now own same should through while
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split ASCII words/numbers and CJK characters, drop common English stopwords."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw[0].isascii():
            if len(raw) > 1 and raw not in STOPWORDS:
                tokens.append(raw)
        else:
            tokens.append(raw)
    return tokens
