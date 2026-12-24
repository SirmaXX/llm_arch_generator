"""Tokenizer roundtrip ve dogruluk testleri.

Calistir: python3 -m unittest tests.test_tokenizers -v
veya:     python3 -m pytest tests/ -v   (pytest varsa)
"""
import os
import sys
import time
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
)

ALL = [CharTokenizer, BPETokenizer, WordPieceTokenizer, UnigramTokenizer, SentencePieceTokenizer, TiktokenTokenizer, WordTokenizer]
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
        tok = UnigramTokenizer(DOCS, vocab_size=50)
        text = "hello world"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_all_have_bos_and_vocab(self):
        for cls, kwargs in [
            (CharTokenizer, {}),
            (BPETokenizer, {"merge_count": 10}),
            (WordPieceTokenizer, {"merge_count": 10}),
            (UnigramTokenizer, {"vocab_size": 40}),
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
        tok = SentencePieceTokenizer(DOCS, vocab_size=50)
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

    def test_new_all_have_bos_and_vocab(self):
        for cls, kwargs in [
            (SentencePieceTokenizer, {"vocab_size": 50}),
            (TiktokenTokenizer, {"merge_count": 20}),
            (WordTokenizer, {}),
        ]:
            tok = cls(DOCS, **kwargs)
            self.assertTrue(hasattr(tok, "BOS"))
            self.assertTrue(hasattr(tok, "vocab_size"))
            ids = tok.encode("hello")
            for i in ids:
                self.assertLess(i, tok.vocab_size,
                                f"{cls.__name__}: id {i} >= vocab_size {tok.vocab_size}")

    def test_every_tokenizer_round_trips_after_encoding_other_texts(self):
        # decode yalnizca id'lere bagli olmali; onceki encode cagrilari sonucu degistirmemeli
        texts = ["hello world", "ai is here", "Python Code!", "ocak, şubat"]
        for cls in ALL:
            tok = cls(DOCS + texts)
            encoded = [tok.encode(t) for t in texts]
            with self.subTest(cls.__name__):
                self.assertEqual([tok.decode(ids) for ids in encoded], texts)

    def test_every_single_token_can_be_decoded(self):
        for cls in ALL:
            tok = cls(DOCS)
            with self.subTest(cls.__name__):
                for i in range(tok.vocab_size):
                    self.assertIsInstance(tok.decode([i]), str)

    def test_subword_tokenizers_compress_repeated_text(self):
        docs = ["low lower lowest"] * 5
        for cls in (BPETokenizer, WordPieceTokenizer, UnigramTokenizer, SentencePieceTokenizer, TiktokenTokenizer):
            with self.subTest(cls.__name__):
                self.assertLess(len(cls(docs).encode(docs[0])), len(docs[0]) / 2)

    def test_unigram_picks_the_most_probable_split(self):
        tok = UnigramTokenizer(["ab ab ab abc"], vocab_size=20)
        ids = tok.encode("abc")
        best = sum(tok.scores[tok.vocab[i]] for i in ids)
        self.assertGreaterEqual(best, sum(tok.scores[c] for c in "abc"))

    def test_wordpiece_marks_continuations(self):
        tok = WordPieceTokenizer(["low lower lowest"] * 5)
        tokens = [tok.vocab[i] for i in tok.encode("lowest low")]
        self.assertFalse(tokens[0].startswith("##"))
        self.assertTrue(all(t.startswith("##") for t in tokens[1:-1]) and not tokens[-1].startswith("##"), tokens)

    def test_word_tokenizer_limits_vocab_and_keeps_unknown_words(self):
        tok = WordTokenizer(["a a a b b c"], vocab_size=3)
        self.assertEqual(tok.vocab, ["<unk>", "a", "b"])
        self.assertEqual(tok.decode(tok.encode("a c b")), "a <unk> b")

    def test_unknown_characters_are_skipped(self):
        for cls in (CharTokenizer, BPETokenizer, WordPieceTokenizer, UnigramTokenizer, SentencePieceTokenizer):
            with self.subTest(cls.__name__):
                self.assertEqual(cls(["abc abc"]).decode(cls(["abc abc"]).encode("a€bc")), "abc")

    def test_training_is_fast_on_the_real_datasets(self):
        root = os.path.join(os.path.dirname(__file__), "..", "datasets")
        for name in ("names.txt", "shakespeare.txt"):
            with open(os.path.join(root, name), encoding="utf-8") as f:
                docs = [line.strip() for line in f if line.strip()]
            for cls in ALL:
                with self.subTest(f"{cls.__name__} {name}"):
                    start = time.time()
                    tok = cls(docs)
                    self.assertLess(time.time() - start, 8)
                    if cls is not WordTokenizer:
                        self.assertEqual([tok.decode(tok.encode(d)) for d in docs[:50]], docs[:50])

    def test_empty_text_encode(self):
        tok = CharTokenizer(DOCS)
        self.assertEqual(tok.encode(""), [])
        self.assertEqual(tok.decode([]), "")


if __name__ == "__main__":
    unittest.main()
