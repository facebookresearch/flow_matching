# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import pathlib
import random
import re
import time
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TOKENIZER_PATH = _REPO_ROOT / "examples" / "text" / "data" / "tokenizer.py"


def _load_tokenizer():
    spec = importlib.util.spec_from_file_location("_test_wt_tokenizer", _TOKENIZER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reference_detokenizer(string: str) -> str:
    """Reference implementation matching the original regex semantics on short strings."""
    string = string.replace("s '", "s'")
    string = re.sub(r"/' [0-9]/", r"/'[0-9]/", string)
    string = string.replace(" @-@ ", "-")
    string = string.replace(" @,@ ", ",")
    string = string.replace(" @.@ ", ".")
    string = string.replace(" : ", ": ")
    string = string.replace(" ; ", "; ")
    string = string.replace(" . ", ". ")
    string = string.replace(" ! ", "! ")
    string = string.replace(" ? ", "? ")
    string = string.replace(" , ", ", ")
    string = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", string)
    string = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", string)
    string = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", string)
    string = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', string)
    string = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", string)
    string = string.replace("= = = =", "====")
    string = string.replace("= = =", "===")
    string = string.replace("= =", "==")
    string = string.replace(" " + chr(176) + " ", chr(176))
    string = string.replace(" \n", "\n")
    string = string.replace("\n ", "\n")
    string = string.replace(" N ", " 1 ")
    string = string.replace(" 's", "'s")
    return string


class TestTokenizerReDoS(unittest.TestCase):
    def test_wt_detokenizer_matches_reference_on_short_and_random_inputs(self) -> None:
        mod = _load_tokenizer()
        cases = [
            "Hello , world ! 1 @-@ 2 ( test ) . ",
            "(   ) [  a  ] { \t b \n } \"  hi  \" '  yo  '",
            "( a ( b ) ) [ x [ y ] ] { p { q } }",
            'unclosed ( bracket and " quote and [ list',
            "nested \" ( ' a ' ) \" and '' and \"\"",
            "25 " + chr(176) + " C = = = = N 's",
        ]
        for sample in cases:
            with self.subTest(sample=sample):
                self.assertEqual(
                    mod.wt_detokenizer(sample), _reference_detokenizer(sample)
                )

        rng = random.Random(1333)
        alphabet = ["a", "b", " ", "\t", "\n", "(", ")", "[", "]", "{", "}", '"', "'"]
        for i in range(200):
            sample = "".join(rng.choices(alphabet, k=32))
            with self.subTest(rand_case=i):
                self.assertEqual(
                    mod.wt_detokenizer(sample), _reference_detokenizer(sample)
                )

    def test_wt_detokenizer_linear_time_on_unclosed_delimiters(self) -> None:
        mod = _load_tokenizer()
        # Fast-fail gate at N=2000 (takes >3s on cubic backtracking) before running
        # larger N=20000 subtests so any regression fails in seconds rather than hanging.
        t0 = time.perf_counter()
        mod.wt_detokenizer("(" + " " * 2000)
        elapsed_small = time.perf_counter() - t0
        self.assertLess(
            elapsed_small,
            0.5,
            f"wt_detokenizer took {elapsed_small:.3f}s on N=2000 unclosed '(' (ReDoS)",
        )

        payloads = {
            "paren_spaces": "(" + " " * 20000,
            "bracket_spaces": "[" + " " * 20000,
            "brace_spaces": "{" + " " * 20000,
            "dquote_spaces": '"' + " " * 20000,
            "squote_spaces": "'" + " " * 20000,
            "many_open_parens": "(" * 20000,
            "closed_then_unclosed": "( ok ) " + "(" * 10000 + " " * 10000,
            "closed_then_unclosed_quote": '" ok " ' + '"' + " " * 20000,
        }
        for name, payload in payloads.items():
            with self.subTest(name=name):
                t0 = time.perf_counter()
                result = mod.wt_detokenizer(payload)
                elapsed = time.perf_counter() - t0
                self.assertLess(
                    elapsed,
                    0.5,
                    f"wt_detokenizer took {elapsed:.3f}s on {name} (ReDoS regression)",
                )
                self.assertIsInstance(result, str)


if __name__ == "__main__":
    unittest.main()
