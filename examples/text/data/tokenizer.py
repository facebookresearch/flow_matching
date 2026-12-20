# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# This implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

import re
from typing import Pattern, Tuple

_DELIMITED_PATTERNS: Tuple[Tuple[str, str, Pattern[str]], ...] = (
    ("(", ")", re.compile(r"\(([^)]*)\)")),
    ("[", "]", re.compile(r"\[([^\]]*)\]")),
    ("{", "}", re.compile(r"\{([^}]*)\}")),
    ('"', '"', re.compile(r'"([^"]*)"')),
    ("'", "'", re.compile(r"'([^']*)'")),
)


def _strip_delimited(
    string: str, open_ch: str, close_ch: str, pattern: Pattern[str]
) -> str:
    """Strip inner boundary whitespace inside matched delimiter pairs in O(N) time."""
    last_close = string.rfind(close_ch)
    if last_close == -1:
        return string
    prefix = string[: last_close + 1]
    suffix = string[last_close + 1 :]
    return (
        pattern.sub(
            lambda match: f"{open_ch}{match.group(1).strip()}{close_ch}",
            prefix,
        )
        + suffix
    )


def wt_detokenizer(string: str) -> str:
    # contractions
    string = string.replace("s '", "s'")
    string = re.sub(r"/' [0-9]/", r"/'[0-9]/", string)
    # number separators
    string = string.replace(" @-@ ", "-")
    string = string.replace(" @,@ ", ",")
    string = string.replace(" @.@ ", ".")
    # punctuation
    string = string.replace(" : ", ": ")
    string = string.replace(" ; ", "; ")
    string = string.replace(" . ", ". ")
    string = string.replace(" ! ", "! ")
    string = string.replace(" ? ", "? ")
    string = string.replace(" , ", ", ")
    # double brackets (linear-time replacement avoids O(N^3) ReDoS on unclosed delimiters)
    for open_ch, close_ch, pattern in _DELIMITED_PATTERNS:
        string = _strip_delimited(string, open_ch, close_ch, pattern)
    # miscellaneous
    string = string.replace("= = = =", "====")
    string = string.replace("= = =", "===")
    string = string.replace("= =", "==")
    string = string.replace(" " + chr(176) + " ", chr(176))
    string = string.replace(" \n", "\n")
    string = string.replace("\n ", "\n")
    string = string.replace(" N ", " 1 ")
    string = string.replace(" 's", "'s")
    return string
