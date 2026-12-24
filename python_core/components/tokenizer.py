"""Tokenizer'lar.

Bu dosya tek kaynaktir: generate_manifest.py buradaki siniflarin kaynak kodunu
web_ui/js/tokenizer_sources.js'e gomer ve uretilen Python/PyTorch kodu aynen bunlari kullanir.
Sinif argumanlari node parametreleriyle ayni adi tasir.
"""
import math
import re

COMPONENT_META = {
    "category": "tokenizer",
    "category_label": "Tokenizer",
    "components": [
        {
            "id": "char_tokenizer",
            "label": "Char Tokenizer",
            "description": "Karakter seviyesi tokenizasyon. Her karakter bir token. Basit ama kucuk verilerde etkili.",
            "inputs": 0,
            "outputs": 1,
            "params": [],
            "python_class": "CharTokenizer"
        },
        {
            "id": "bpe_tokenizer",
            "label": "BPE Tokenizer",
            "description": "Byte Pair Encoding. En sik karakter ciftlerini birlestirerek alt-kelime birimleri olusturur. GPT-2 tarzi.",
            "inputs": 0,
            "outputs": 1,
            "params": ["merge_count"],
            "python_class": "BPETokenizer"
        },
        {
            "id": "wordpiece_tokenizer",
            "label": "WordPiece Tokenizer",
            "description": "BERT tarzi: kelime ici parcalar ## ile isaretlenir, en uzun eslesen parca secilir. Birlestirmeler olabilirlik puaniyla secilir.",
            "inputs": 0,
            "outputs": 1,
            "params": ["merge_count"],
            "python_class": "WordPieceTokenizer"
        },
        {
            "id": "unigram_tokenizer",
            "label": "Unigram Tokenizer",
            "description": "Her parcaya bir olasilik verir ve kelimenin en olasi bolunmesini (Viterbi) secer. T5, XLNet.",
            "inputs": 0,
            "outputs": 1,
            "params": ["vocab_size"],
            "python_class": "UnigramTokenizer"
        },
        {
            "id": "sentencepiece_tokenizer",
            "label": "SentencePiece Tokenizer",
            "description": "Boslugu da bir sembol (▁) sayar ve hedef sozluk boyutuna kadar BPE uygular. Llama-2, Mistral, Gemma.",
            "inputs": 0,
            "outputs": 1,
            "params": ["vocab_size"],
            "python_class": "SentencePieceTokenizer"
        },
        {
            "id": "tiktoken_tokenizer",
            "label": "Tiktoken Tokenizer",
            "description": "OpenAI tiktoken tarzi byte seviyesi BPE: ilk 256 token byte'lardir, bu yuzden her metin kodlanabilir. GPT-4, gpt-oss, Llama-3.",
            "inputs": 0,
            "outputs": 1,
            "params": ["merge_count"],
            "python_class": "TiktokenTokenizer"
        },
        {
            "id": "word_tokenizer",
            "label": "Word Tokenizer",
            "description": "Her kelime bir token. En sik kelimeler sozluge girer, digerleri <unk> olur.",
            "inputs": 0,
            "outputs": 1,
            "params": ["vocab_size"],
            "python_class": "WordTokenizer"
        }
    ]
}


def split_words(text):
    # Bosluk, kendisinden sonraki kelimeye baglanir: 'a bc' -> ['a', ' bc']
    return re.findall(r'\s*\S+|\s+', text)


def count_items(items):
    counts = {}
    for item in items: counts[item] = counts.get(item, 0) + 1
    return counts


def merge_pair(parts, pair, merged):
    out, i = [], 0
    while i < len(parts):
        if i + 1 < len(parts) and (parts[i], parts[i + 1]) == pair:
            out.append(merged); i += 2
        else:
            out.append(parts[i]); i += 1
    return out


def train_merges(word_counts, num_merges, join, likelihood=False):
    # En iyi komsu cifti num_merges kez birlestirir; yalnizca degisen kelimeler yeniden sayilir.
    # likelihood: BPE'deki siklik yerine WordPiece puani, siklik(ab) / (siklik(a) * siklik(b))
    words, counts = [list(w) for w in word_counts], list(word_counts.values())
    pair_counts, unit_counts, where, merges = {}, {}, {}, {}
    def update(i, sign):
        for unit in words[i]: unit_counts[unit] = unit_counts.get(unit, 0) + sign * counts[i]
        for pair in zip(words[i], words[i][1:]):
            pair_counts[pair] = pair_counts.get(pair, 0) + sign * counts[i]
            if sign > 0: where.setdefault(pair, set()).add(i)
    for i in range(len(words)): update(i, 1)
    min_count = max(2, sum(counts) // 500) if likelihood else 1  # nadir ciftler puani sisirmesin
    def score(pair):
        if not likelihood: return pair_counts[pair]
        return pair_counts[pair] / (unit_counts[pair[0]] * unit_counts[pair[1]])
    for step in range(num_merges):
        candidates = [pair for pair, c in pair_counts.items() if c >= min_count]
        if not candidates: break
        best = max(candidates, key=score)
        merges[best] = join(best, step)
        for i in sorted(where[best]):
            update(i, -1)
            words[i] = merge_pair(words[i], best, merges[best])
            update(i, 1)
    return merges


def apply_merges(parts, merges, ranks):
    # Egitimdeki sirayla: once ogrenilen birlestirme once uygulanir
    while len(parts) > 1:
        pair = min(zip(parts, parts[1:]), key=lambda p: ranks.get(p, len(ranks)))
        if pair not in merges: break
        parts = merge_pair(parts, pair, merges[pair])
    return parts


class CharTokenizer:
    def __init__(self, docs):
        self.uchars = sorted(set(''.join(docs)))
        self.vocab = self.uchars
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1
    def encode(self, text):
        return [self.ids[ch] for ch in text if ch in self.ids]
    def decode(self, ids):
        return ''.join(self.vocab[i] for i in ids if i < len(self.vocab))


class BPETokenizer:
    def __init__(self, docs, merge_count=100):
        words = count_items(w for doc in docs for w in split_words(doc))
        self.uchars = sorted({ch for word in words for ch in word})
        self.merges = train_merges(words, merge_count, lambda pair, step: pair[0] + pair[1])
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = list(dict.fromkeys(self.uchars + list(self.merges.values())))
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1
    def encode(self, text):
        known = ''.join(ch for ch in text if ch in self.ids)
        return [self.ids[t] for word in split_words(known) for t in apply_merges(list(word), self.merges, self.ranks)]
    def decode(self, ids):
        return ''.join(self.vocab[i] for i in ids if i < len(self.vocab))


class WordPieceTokenizer:
    def __init__(self, docs, merge_count=100):
        words = count_items(w for doc in docs for w in doc.split())
        self.uchars = sorted({ch for word in words for ch in word})
        pieces = {(word[0], *('##' + ch for ch in word[1:])): count for word, count in words.items()}
        merges = train_merges(pieces, merge_count, lambda pair, step: pair[0] + pair[1][2:], likelihood=True)
        self.vocab = list(dict.fromkeys(self.uchars + ['##' + ch for ch in self.uchars] + list(merges.values())))
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1
    def encode(self, text):
        result = []
        for word in ''.join(ch for ch in text if ch in self.ids or ch.isspace()).split():
            start = 0
            while start < len(word):  # en uzun eslesen parca
                prefix = '##' if start > 0 else ''
                end = next(e for e in range(len(word), start, -1) if prefix + word[start:e] in self.ids)
                result.append(self.ids[prefix + word[start:end]])
                start = end
        return result
    def decode(self, ids):
        text = ''.join(t[2:] if t.startswith('##') and len(t) > 2 else ' ' + t for t in (self.vocab[i] for i in ids if i < len(self.vocab)))
        return text.strip()


class UnigramTokenizer:
    def __init__(self, docs, vocab_size=200, max_piece=6):
        words = count_items(w for doc in docs for w in split_words(doc))
        counts = {}
        for word, count in words.items():
            for i in range(len(word)):
                for j in range(i + 1, min(len(word), i + max_piece) + 1):
                    counts[word[i:j]] = counts.get(word[i:j], 0) + count
        self.max_piece = max_piece
        self.uchars = sorted(p for p in counts if len(p) == 1)
        pieces = sorted((p for p in counts if len(p) > 1), key=lambda p: (-counts[p] * len(p), p))
        self.vocab = self.uchars + pieces[:max(0, vocab_size - len(self.uchars))]
        total = sum(counts[p] for p in self.vocab)
        self.scores = {p: math.log(counts[p] / total) for p in self.vocab}
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1
    def encode(self, text):
        text = ''.join(ch for ch in text if ch in self.ids)
        # Viterbi: best[i] = text[:i] icin en yuksek toplam log-olasilik ve son parcanin baslangici
        best = [(0.0, 0)]
        for end in range(1, len(text) + 1):
            starts = range(max(0, end - self.max_piece), end)
            best.append(max((best[s][0] + self.scores[text[s:end]], s) for s in starts if text[s:end] in self.scores))
        result, end = [], len(text)
        while end > 0:
            start = best[end][1]
            result.append(self.ids[text[start:end]])
            end = start
        return result[::-1]
    def decode(self, ids):
        return ''.join(self.vocab[i] for i in ids if i < len(self.vocab))


class SentencePieceTokenizer:
    def __init__(self, docs, vocab_size=200):
        words = count_items(w for doc in docs for w in self.split(doc))
        self.uchars = sorted({ch for word in words for ch in word})
        self.merges = train_merges(words, max(0, vocab_size - len(self.uchars)), lambda pair, step: pair[0] + pair[1])
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = list(dict.fromkeys(self.uchars + list(self.merges.values())))
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1
    def split(self, text):
        # Metnin basina da bosluk eklenir; boylece kelime basta da ortada da ayni parcalara ayrilir
        return [w.replace(' ', '▁') for w in split_words(' ' + text)]
    def encode(self, text):
        if not text: return []
        return [self.ids[t] for word in self.split(text) for t in apply_merges([ch for ch in word if ch in self.ids], self.merges, self.ranks)]
    def decode(self, ids):
        text = ''.join(self.vocab[i] for i in ids if i < len(self.vocab)).replace('▁', ' ')
        return text[1:] if text.startswith(' ') else text


class TiktokenTokenizer:
    PATTERN = r"'(?:[sdmt]|ll|ve|re)| ?\w+| ?[^\s\w]+|\s+"
    def __init__(self, docs, merge_count=100):
        words = count_items(tuple(w.encode('utf-8')) for doc in docs for w in re.findall(self.PATTERN, doc))
        self.merges = train_merges(words, merge_count, lambda pair, step: 256 + step)
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges: self.vocab.append(self.vocab[a] + self.vocab[b])
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1
    def encode(self, text):
        return [t for w in re.findall(self.PATTERN, text) for t in apply_merges(list(w.encode('utf-8')), self.merges, self.ranks)]
    def decode(self, ids):
        return b''.join(self.vocab[i] for i in ids if i < len(self.vocab)).decode('utf-8', errors='replace')


class WordTokenizer:
    def __init__(self, docs, vocab_size=200):
        counts = count_items(w for doc in docs for w in doc.split())
        common = sorted(counts, key=lambda w: (-counts[w], w))[:max(0, vocab_size - 1)]
        self.vocab = ['<unk>'] + common
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1
    def encode(self, text):
        return [self.ids.get(w, 0) for w in text.split()]
    def decode(self, ids):
        return ' '.join(self.vocab[i] for i in ids if i < len(self.vocab))
