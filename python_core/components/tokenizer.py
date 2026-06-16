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
            "params": []
        },
        {
            "id": "bpe_tokenizer",
            "label": "BPE Tokenizer",
            "description": "Byte Pair Encoding. En sik karakter ciftlerini birlestirerek alt-kelime birimleri olusturur. GPT-2 tarzi.",
            "inputs": 0,
            "outputs": 1,
            "params": ["merge_count"]
        },
        {
            "id": "wordpiece_tokenizer",
            "label": "WordPiece Tokenizer",
            "description": "WordPiece: BERT tarzi alt-kelime tokenizasyon. Likelihood bazli merge secimi.",
            "inputs": 0,
            "outputs": 1,
            "params": ["merge_count"]
        },
        {
            "id": "unigram_tokenizer",
            "label": "Unigram Tokenizer",
            "description": "Unigram: SentencePiece tarzi olasilik bazli tokenizasyon. En olasi parcalamayi secer.",
            "inputs": 0,
            "outputs": 1,
            "params": ["vocab_size"]
        },
        {
            "id": "sentencepiece_tokenizer",
            "label": "SentencePiece Tokenizer",
            "description": "SentencePiece: Google'in dilden bagimsiz alt-kelime tokenizeri. Unigram + BPE hibrit yaklasim.",
            "inputs": 0,
            "outputs": 1,
            "params": ["vocab_size", "merge_count"]
        },
        {
            "id": "tiktoken_tokenizer",
            "label": "Tiktoken Tokenizer",
            "description": "OpenAI tiktoken tarzi byte-seviyesi BPE. GPT-4/o1 ile ayni prensipte, regex tabanli cozumleme.",
            "inputs": 0,
            "outputs": 1,
            "params": ["merge_count"]
        },
        {
            "id": "word_tokenizer",
            "label": "Word Tokenizer",
            "description": "Basit bosluk/kelime bazli tokenizasyon. Her kelime bir token. Hizli ve belirgin.",
            "inputs": 0,
            "outputs": 1,
            "params": []
        },
        {
            "id": "minhash_tokenizer",
            "label": "MinHash Tokenizer",
            "description": "MinHash tabanli deneysel tokenizer. n-gram imzalari ile kelime dagarcigi olmadan tokenizasyon.",
            "inputs": 0,
            "outputs": 1,
            "params": ["n_gram", "n_sigs"]
        }
    ]
}


class CharTokenizer:
    def __init__(self, docs):
        self.uchars = sorted(set(''.join(docs)))
        self.BOS = len(self.uchars)
        self.vocab_size = len(self.uchars) + 1

    def encode(self, text):
        return [self.uchars.index(ch) for ch in text if ch in self.uchars]

    def decode(self, ids):
        return ''.join(self.uchars[i] for i in ids if i < len(self.uchars))


class BPETokenizer:
    def __init__(self, docs, merge_count=100):
        self.merge_count = merge_count
        all_text = ''.join(docs)
        self.uchars = sorted(set(all_text))
        self.merges = {}
        self.vocab = list(self.uchars)
        self._train(all_text, merge_count)
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1

    def _get_pairs(self, tokens):
        counts = {}
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _train(self, text, num_merges):
        tokens = list(text)
        for i in range(num_merges):
            pairs = self._get_pairs(tokens)
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            new_token = best[0] + best[1]
            self.merges[best] = new_token
            if new_token not in self.vocab:
                self.vocab.append(new_token)
            new_tokens = []
            j = 0
            while j < len(tokens):
                if j < len(tokens) - 1 and (tokens[j], tokens[j + 1]) == best:
                    new_tokens.append(new_token)
                    j += 2
                else:
                    new_tokens.append(tokens[j])
                    j += 1
            tokens = new_tokens

    def encode(self, text):
        tokens = list(text)
        while len(tokens) >= 2:
            pairs = {}
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                if pair in self.merges:
                    pairs[pair] = pairs.get(pair, 0) + 1
            if not pairs:
                break
            merge_order = list(self.merges.keys())
            best = min(pairs.keys(), key=lambda p: merge_order.index(p) if p in self.merges else float('inf'))
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == best:
                    new_tokens.append(self.merges[best])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        result = []
        for t in tokens:
            if t in self.vocab:
                result.append(self.vocab.index(t))
        return result

    def decode(self, ids):
        return ''.join(self.vocab[i] for i in ids if i < len(self.vocab))


class WordPieceTokenizer:
    def __init__(self, docs, merge_count=100):
        self.merge_count = merge_count
        all_text = ''.join(docs)
        self.uchars = sorted(set(all_text))
        self.vocab = list(self.uchars)
        self.merges = {}
        self._train(docs, merge_count)
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1
        self.word_boundaries = set()

    def _train(self, docs, num_merges):
        words = []
        for doc in docs:
            for word in doc.split():
                words.append(list(word))
        for i in range(num_merges):
            pair_counts = {}
            for word in words:
                for j in range(len(word) - 1):
                    pair = (word[j], word[j + 1])
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)
            new_token = best[0] + best[1]
            self.merges[best] = new_token
            if new_token not in self.vocab:
                self.vocab.append(new_token)
            for word in words:
                new_word = []
                j = 0
                while j < len(word):
                    if j < len(word) - 1 and (word[j], word[j + 1]) == best:
                        new_word.append(new_token)
                        j += 2
                    else:
                        new_word.append(word[j])
                        j += 1
                word[:] = new_word

    def encode(self, text):
        result = []
        for word in text.split():
            start_idx = len(result)
            tokens = list(word)
            changed = True
            while changed:
                changed = False
                new_tokens = []
                i = 0
                while i < len(tokens):
                    if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) in self.merges:
                        new_tokens.append(self.merges[(tokens[i], tokens[i + 1])])
                        i += 2
                        changed = True
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                tokens = new_tokens
            for t in tokens:
                if t in self.vocab:
                    result.append(self.vocab.index(t))
            if result:
                self.word_boundaries.add(len(result) - 1)
        return result

    def decode(self, ids):
        parts = []
        current = []
        for idx, i in enumerate(ids):
            token = self.vocab[i] if i < len(self.vocab) else '?'
            current.append(token)
            if idx in self.word_boundaries:
                parts.append(''.join(current))
                current = []
        if current:
            parts.append(''.join(current))
        return ' '.join(parts)


class UnigramTokenizer:
    def __init__(self, docs, target_vocab_size=200):
        import math
        all_text = ''.join(docs)
        self.uchars = sorted(set(all_text))
        self.vocab = list(self.uchars)
        self.scores = {ch: -1.0 for ch in self.uchars}
        pair_counts = {}
        for i in range(len(all_text) - 1):
            pair = all_text[i] + all_text[i + 1]
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
        for pair, cnt in sorted(pair_counts.items(), key=lambda x: -x[1]):
            if len(self.vocab) >= target_vocab_size:
                break
            if pair not in self.vocab:
                self.vocab.append(pair)
                self.scores[pair] = -math.log(cnt / len(all_text))
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1

    def encode(self, text):
        result = []
        i = 0
        while i < len(text):
            best_len = 1
            best_id = -1
            for l in range(min(8, len(text) - i), 0, -1):
                sub = text[i:i + l]
                if sub in self.vocab:
                    best_len = l
                    best_id = self.vocab.index(sub)
                    break
            if best_id >= 0:
                result.append(best_id)
            i += best_len
        return result

    def decode(self, ids):
        return ''.join(self.vocab[i] if i < len(self.vocab) else '?' for i in ids)


class SentencePieceTokenizer:
    def __init__(self, docs, vocab_size=200, merge_count=50):
        import math
        all_text = ''.join(docs)
        self.uchars = sorted(set(all_text))
        self.vocab = list(self.uchars)
        self.scores = {ch: -1.0 for ch in self.uchars}
        pair_counts = {}
        for i in range(len(all_text) - 1):
            pair = all_text[i] + all_text[i + 1]
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
        for pair, cnt in sorted(pair_counts.items(), key=lambda x: -x[1]):
            if len(self.vocab) >= vocab_size:
                break
            if pair not in self.vocab:
                self.vocab.append(pair)
                self.scores[pair] = -math.log(cnt / len(all_text))
        tokens = list(all_text)
        for _ in range(merge_count):
            pairs = {}
            for i in range(len(tokens) - 1):
                p = tokens[i] + tokens[i + 1]
                pairs[p] = pairs.get(p, 0) + 1
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            new_tokens, j = [], 0
            while j < len(tokens):
                if j < len(tokens) - 1 and tokens[j] + tokens[j + 1] == best:
                    new_tokens.append(best)
                    j += 2
                else:
                    new_tokens.append(tokens[j])
                    j += 1
            tokens = new_tokens
            if best not in self.vocab:
                self.vocab.append(best)
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1

    def encode(self, text):
        result, i = [], 0
        while i < len(text):
            best_len, best_id = 1, -1
            for l in range(min(12, len(text) - i), 0, -1):
                sub = text[i:i + l]
                if sub in self.vocab:
                    best_len, best_id = l, self.vocab.index(sub)
                    break
            if best_id >= 0:
                result.append(best_id)
            i += best_len
        return result

    def decode(self, ids):
        return ''.join(self.vocab[i] if i < len(self.vocab) else '?' for i in ids)


class TiktokenTokenizer:
    def __init__(self, docs, merge_count=100):
        all_text = ''.join(docs)
        all_bytes = all_text.encode('utf-8')
        unique_bytes = sorted(set(all_bytes))
        self.byte_to_char = {b: chr(256 + i) for i, b in enumerate(unique_bytes)}
        self.char_to_byte = {c: b for b, c in self.byte_to_char.items()}
        byte_text = ''.join(self.byte_to_char[b] for b in all_bytes)
        self.vocab = sorted(set(byte_text))
        self.merges = {}
        self.vocab_tokens = list(self.vocab)
        self._train(byte_text, merge_count)
        self.BOS = len(self.vocab_tokens)
        self.vocab_size = len(self.vocab_tokens) + 1

    def _train(self, text, num_merges):
        tokens = list(text)
        for _ in range(num_merges):
            pairs = {}
            for j in range(len(tokens) - 1):
                p = tokens[j] + tokens[j + 1]
                pairs[p] = pairs.get(p, 0) + 1
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            self.merges[best] = best
            if best not in self.vocab_tokens:
                self.vocab_tokens.append(best)
            new_tokens, j = [], 0
            while j < len(tokens):
                if j < len(tokens) - 1 and tokens[j] + tokens[j + 1] == best:
                    new_tokens.append(best)
                    j += 2
                else:
                    new_tokens.append(tokens[j])
                    j += 1
            tokens = new_tokens

    def encode(self, text):
        raw_bytes = text.encode('utf-8')
        tokens = [self.byte_to_char.get(b, chr(256)) for b in raw_bytes]
        while len(tokens) >= 2:
            pairs = {}
            for i in range(len(tokens) - 1):
                p = tokens[i] + tokens[i + 1]
                if p in self.merges:
                    pairs[p] = pairs.get(p, 0) + 1
            if not pairs:
                break
            merge_order = list(self.merges.keys())
            best = min(pairs.keys(), key=lambda p: merge_order.index(p) if p in self.merges else float('inf'))
            new_tokens, i = [], 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] + tokens[i + 1] == best:
                    new_tokens.append(self.merges[best])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        result = []
        for t in tokens:
            if t in self.vocab_tokens:
                result.append(self.vocab_tokens.index(t))
        return result

    def decode(self, ids):
        chars = []
        for i in ids:
            if i < len(self.vocab_tokens):
                chars.append(self.vocab_tokens[i])
        raw_bytes = []
        for c in ''.join(chars):
            if c in self.char_to_byte:
                raw_bytes.append(self.char_to_byte[c])
            else:
                raw_bytes.append(32)
        return bytes(raw_bytes).decode('utf-8', errors='replace')


class WordTokenizer:
    def __init__(self, docs):
        all_words = []
        for doc in docs:
            all_words.extend(doc.lower().split())
        self.vocab = sorted(set(all_words))
        self.BOS = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1

    def encode(self, text):
        tokens = text.lower().split()
        return [self.vocab.index(w) for w in tokens if w in self.vocab]

    def decode(self, ids):
        return ' '.join(self.vocab[i] if i < len(self.vocab) else '?' for i in ids)


class MinHashTokenizer:
    def __init__(self, docs, n_gram=3, n_sigs=8):
        self.n_gram = n_gram
        self.n_sigs = n_sigs
        all_ngrams = set()
        for doc in docs:
            for i in range(len(doc) - n_gram + 1):
                all_ngrams.add(doc[i:i + n_gram])
        self.ngram_list = sorted(all_ngrams)
        self.BOS = n_sigs
        self.vocab_size = n_sigs + 1

    def _signature(self, text):
        sigs = [0] * self.n_sigs
        for i in range(len(text) - self.n_gram + 1):
            ng = text[i:i + self.n_gram]
            if ng in self.ngram_list:
                h = hash(ng)
                for k in range(self.n_sigs):
                    sigs[k] = max(sigs[k], h ^ (k * 0x9E3779B97F4A7C15))
        return [abs(s) % 1000 for s in sigs]

    def encode(self, text):
        sigs = self._signature(text)
        return [s % self.vocab_size for s in sigs]

    def decode(self, ids):
        return '[minhash:' + '-'.join(str(i) for i in ids) + ']'
