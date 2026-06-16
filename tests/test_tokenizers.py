"""Tokenizer roundtrip ve dogruluk testleri.

Calistir: python3 -m unittest tests.test_tokenizers -v
veya:     python3 -m pytest tests/ -v   (pytest varsa)
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python_core"))

from components.tokenizer import (
    CharTokenizer,
    BPETokenizer,
    WordPieceTokenizer,
    UnigramTokenizer,
    SentencePieceTokenizer,
    TiktokenTokenizer,
    WordTokenizer,
    MinHashTokenizer,
)

DOCS = ["hello world", "test llm model", "ai is here", "python code rocks"]


class TestTokenizers(unittest.TestCase):
    def test_char_roundtrip(self):
        tok = CharTokenizer(DOCS)
        text = "hello world"
        self.assertEqual(tok.decode(tok.encode(text)), text)
        self.assertEqual(tok.vocab_size, len(tok.uchars) + 1)

    def test_bpe_roundtrip(self):
        tok = BPETokenizer(DOCS, merge_count=20)
        text = "hello world"
        self.assertEqual(tok.decode(tok.encode(text)), text)
        self.assertGreaterEqual(tok.vocab_size, len(tok.uchars))

    def test_wordpiece_roundtrip(self):
        tok = WordPieceTokenizer(DOCS, merge_count=20)
        text = "hello world"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_unigram_roundtrip(self):
        tok = UnigramTokenizer(DOCS, target_vocab_size=50)
        text = "hello world"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_all_have_bos_and_vocab(self):
        for cls, kwargs in [
            (CharTokenizer, {}),
            (BPETokenizer, {"merge_count": 10}),
            (WordPieceTokenizer, {"merge_count": 10}),
            (UnigramTokenizer, {"target_vocab_size": 40}),
        ]:
            tok = cls(DOCS, **kwargs)
            self.assertTrue(hasattr(tok, "BOS"))
            self.assertTrue(hasattr(tok, "vocab_size"))
            self.assertEqual(tok.BOS, tok.vocab_size - 1)
            # encode ciktisi vocab sinirlari icinde olmali
            ids = tok.encode("hello")
            for i in ids:
                self.assertLess(i, tok.vocab_size)

    def test_sentencepiece_roundtrip(self):
        tok = SentencePieceTokenizer(DOCS, vocab_size=50, merge_count=10)
        text = "hello world"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_tiktoken_roundtrip(self):
        tok = TiktokenTokenizer(DOCS, merge_count=20)
        text = "hello world"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_word_roundtrip(self):
        tok = WordTokenizer(DOCS)
        text = "hello world"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_minhash_encode_decode(self):
        tok = MinHashTokenizer(DOCS, n_gram=3, n_sigs=8)
        text = "hello"
        ids = tok.encode(text)
        self.assertEqual(len(ids), 8)
        decoded = tok.decode(ids)
        self.assertTrue(decoded.startswith('[minhash:'))

    def test_new_all_have_bos_and_vocab(self):
        for cls, kwargs in [
            (SentencePieceTokenizer, {"vocab_size": 50, "merge_count": 10}),
            (TiktokenTokenizer, {"merge_count": 20}),
            (WordTokenizer, {}),
            (MinHashTokenizer, {"n_gram": 3, "n_sigs": 8}),
        ]:
            tok = cls(DOCS, **kwargs)
            self.assertTrue(hasattr(tok, "BOS"))
            self.assertTrue(hasattr(tok, "vocab_size"))
            ids = tok.encode("hello")
            for i in ids:
                self.assertLess(i, tok.vocab_size,
                                f"{cls.__name__}: id {i} >= vocab_size {tok.vocab_size}")

    def test_empty_text_encode(self):
        tok = CharTokenizer(DOCS)
        self.assertEqual(tok.encode(""), [])
        self.assertEqual(tok.decode([]), "")


if __name__ == "__main__":
    unittest.main()
