"""Shared word tokenization for text feature extractors.

A single tokenizer definition keeps lexical statistics comparable across the
stylometry, affix, and keyword extractors: all three count the same "words".
Tokens are runs of Unicode letters only (no digits, no underscore), so Polish
diacritics are preserved exactly and numbers never pollute lexical features.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

#: Runs of Unicode letters. ``\w`` minus digits and underscore keeps ``godać``
#: intact while excluding ``r2d2``-style tokens and numeric noise.
_WORD_RE = re.compile(r"[^\W\d_]+")


def word_tokens(text: str, *, lowercase: bool = False) -> list[str]:
    """Split ``text`` into letter-only word tokens.

    Args:
        text: Raw input text.
        lowercase: Lowercase tokens (Unicode-aware, diacritics untouched).

    Returns:
        The list of word tokens in document order (possibly empty).
    """
    tokens = _WORD_RE.findall(text)
    if lowercase:
        tokens = [token.lower() for token in tokens]
    return tokens


def map_word_tokens(text: str, function: Callable[[str], str]) -> str:
    """Replace each word token of ``text`` in place.

    Args:
        text: Raw input text.
        function: Called with each token :func:`word_tokens` would return, in
            document order and with its case; returns the replacement.

    Returns:
        The text with its tokens replaced. Everything between them (punctuation,
        digits, spacing) is unchanged.
    """
    return _WORD_RE.sub(lambda match: function(match.group()), text)
