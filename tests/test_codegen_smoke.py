"""Autograd ve uretilen model mantigi icin smoke testler.

Her mimari turu (MHA, GQA, SwiGLU/ReLU/GELU, n_layer>1 + residual) icin
mini bir egitim dongusu calistirir ve loss'un dustugunu dogrular. Bu, codegen.js
ile ayni matematigi (autograd + component fonksiyonlari) kullanir; H2/H3/M6
turu dogruluk hatalarini yakalar.

Calistir: python3 -m unittest tests.test_codegen_smoke -v
"""
import os
import sys
import math
import random
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python_core"))

from autograd import Value
from components.attention import multi_head_attention, grouped_query_attention, multi_query_attention, bidirectional_attention
from components.composite import encoder_block
from components.mlp import swiglu_mlp, relu_mlp, gelu_mlp, glu_mlp, geglu_mlp
from components.normalization import rmsnorm, layernorm


def matrix(nout, nin, std=0.08):
    return [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]


def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


def softmax(logits):
    max_val = max(v.data for v in logits)
    exps = [(v - max_val).exp() for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


def train_model(attn_kind, mlp_kind, n_layer, n_head=4, n_kv_groups=2, steps=40):
    random.seed(0)
    random.seed(0)
    n_embd = 8
    block_size = 8
    docs = ["abcabc", "abab", "bcbc"]
    uchars = sorted(set("".join(docs)))
    BOS = len(uchars)
    vocab_size = len(uchars) + 1
    head_dim = n_embd // n_head

    def make_layer():
        layer = {
            "attn_wq": matrix(n_embd, n_embd),
            "attn_wo": matrix(n_embd, n_embd),
        }
        if attn_kind == "gqa":
            layer["attn_wk"] = matrix(n_kv_groups * head_dim, n_embd)
            layer["attn_wv"] = matrix(n_kv_groups * head_dim, n_embd)
        elif attn_kind == "mqa":
            layer["attn_wk"] = matrix(head_dim, n_embd)
            layer["attn_wv"] = matrix(head_dim, n_embd)
        else:
            layer["attn_wk"] = matrix(n_embd, n_embd)
            layer["attn_wv"] = matrix(n_embd, n_embd)
        if mlp_kind in ("swiglu", "glu", "geglu"):
            layer["wg"] = matrix(4 * n_embd, n_embd)
            layer["wu"] = matrix(4 * n_embd, n_embd)
            layer["wd"] = matrix(n_embd, 4 * n_embd)
        else:
            layer["w1"] = matrix(4 * n_embd, n_embd)
            layer["w2"] = matrix(n_embd, 4 * n_embd)
        return layer

    sd = {
        "wte": matrix(vocab_size, n_embd),
        "wpe": matrix(block_size, n_embd),
        "layers": [make_layer() for _ in range(n_layer)],
        "lm_head": matrix(vocab_size, n_embd),
    }
    params = [p for m in [sd["wte"], sd["wpe"], sd["lm_head"]] for row in m for p in row]
    for layer in sd["layers"]:
        params.extend(p for m in layer.values() for row in m for p in row)

    keys = {i: [] for i in range(n_layer)}
    values = {i: [] for i in range(n_layer)}

    def clear_cache():
        for i in range(n_layer):
            keys[i] = []
            values[i] = []

    def forward(tok_id, pos_id):
        x = [t + p for t, p in zip(sd["wte"][tok_id], sd["wpe"][pos_id])]
        for li in range(n_layer):
            layer = sd["layers"][li]
            x_res = x
            x = rmsnorm(x)
            if attn_kind == "gqa":
                x = grouped_query_attention(x, layer["attn_wq"], layer["attn_wk"], layer["attn_wv"], layer["attn_wo"], keys, values, li, n_head=n_head, n_kv_groups=n_kv_groups)
            elif attn_kind == "mqa":
                x = multi_query_attention(x, layer["attn_wq"], layer["attn_wk"], layer["attn_wv"], layer["attn_wo"], keys, values, li, n_head=n_head)
            else:
                x = multi_head_attention(x, layer["attn_wq"], layer["attn_wk"], layer["attn_wv"], layer["attn_wo"], keys, values, li, n_head=n_head)
            x = [a + b for a, b in zip(x, x_res)]
            x_res = x
            x = rmsnorm(x)
            if mlp_kind == "swiglu":
                x = swiglu_mlp(x, layer["wg"], layer["wu"], layer["wd"])
            elif mlp_kind == "glu":
                x = glu_mlp(x, layer["wg"], layer["wu"], layer["wd"])
            elif mlp_kind == "geglu":
                x = geglu_mlp(x, layer["wg"], layer["wu"], layer["wd"])
            elif mlp_kind == "relu":
                x = relu_mlp(x, layer["w1"], layer["w2"])
            else:
                x = gelu_mlp(x, layer["w1"], layer["w2"])
            x = [a + b for a, b in zip(x, x_res)]
        return linear(x, sd["lm_head"])

    m_opt = [0.0] * len(params)
    v_opt = [0.0] * len(params)
    history = []
    for step in range(steps):
        doc = docs[step % len(docs)]
        tokens = [BOS] + [uchars.index(c) for c in doc] + [BOS]
        clear_cache()
        losses = []
        for pos_id in range(min(block_size, len(tokens) - 1)):
            logits = forward(tokens[pos_id], pos_id)
            probs = softmax(logits)
            target = tokens[pos_id + 1]
            losses.append(-probs[target].log())
        loss = sum(losses) / len(losses)
        loss.backward()
        lr = 0.02 * (1 - step / steps)
        for i, p in enumerate(params):
            m_opt[i] = 0.9 * m_opt[i] + 0.1 * p.grad
            v_opt[i] = 0.99 * v_opt[i] + 0.01 * p.grad ** 2
            p.data -= lr * (m_opt[i] / (v_opt[i] ** 0.5 + 1e-8))
            p.grad = 0
        history.append(loss.data)
    # Gurultuye karsi: ilk birkac adimin ortalamasi vs son birkac adimin ortalamasi
    k = max(1, steps // 4)
    first_avg = sum(history[:k]) / k
    last_avg = sum(history[-k:]) / k
    return first_avg, last_avg


class TestModelSmoke(unittest.TestCase):
    def _assert_trains(self, attn, mlp, n_layer, **kw):
        first, last = train_model(attn, mlp, n_layer, **kw)
        self.assertTrue(math.isfinite(first) and math.isfinite(last),
                        f"loss NaN/inf: {attn}/{mlp}/L{n_layer}")
        self.assertLess(last, first,
                        f"loss dusmedi {attn}/{mlp}/L{n_layer}: {first:.3f} -> {last:.3f}")

    def test_mha_swiglu_1layer(self):
        self._assert_trains("mha", "swiglu", 1)

    def test_mha_relu_2layer(self):
        self._assert_trains("mha", "relu", 2)

    def test_mha_gelu_1layer(self):
        self._assert_trains("mha", "gelu", 1)

    def test_gqa_swiglu_2layer(self):
        self._assert_trains("gqa", "swiglu", 2, n_head=4, n_kv_groups=2)

    def test_gqa_no_index_error_uneven(self):
        # n_head=4, n_kv_groups=2 -> heads_per_group=2; bos
        first, last = train_model("gqa", "relu", 1, n_head=4, n_kv_groups=2, steps=4)
        self.assertTrue(math.isfinite(last))

    def test_mqa_swiglu_1layer(self):
        first, last = train_model("mqa", "swiglu", 1, n_head=4, steps=20)
        self.assertLess(last, first)

    def test_mha_glu_1layer(self):
        first, last = train_model("mha", "glu", 1, steps=20)
        self.assertLess(last, first)

    def test_mha_geglu_1layer(self):
        first, last = train_model("mha", "geglu", 1, steps=20)
        self.assertLess(last, first)


class TestGELUCorrectness(unittest.TestCase):
    def test_gelu_matches_reference(self):
        h_in = [Value(1.0)]
        w1 = [[Value(1.0)]]
        w2 = [[Value(1.0)]]
        out = gelu_mlp(h_in, w1, w2)
        ref = 0.5 * 1.0 * (1 + math.tanh(0.7978845608 * (1.0 + 0.044715)))
        self.assertAlmostEqual(out[0].data, ref, places=4)


class TestBidirectionalAttention(unittest.TestCase):
    def test_bidir_attn_forward_shape(self):
        n_embd, n_head = 8, 4
        head_dim = n_embd // n_head
        T = 3
        x_list = [[Value(random.gauss(0, 0.1)) for _ in range(n_embd)] for _ in range(T)]
        wq = matrix(n_embd, n_embd)
        wk = matrix(n_embd, n_embd)
        wv = matrix(n_embd, n_embd)
        wo = matrix(n_embd, n_embd)
        out = bidirectional_attention(x_list, wq, wk, wv, wo, n_head=n_head)
        self.assertEqual(len(out), T)
        self.assertEqual(len(out[0]), n_embd)

    def test_bidir_attn_backward(self):
        n_embd, n_head = 4, 2
        T = 3
        x_list = [[Value(random.gauss(0, 0.1)) for _ in range(n_embd)] for _ in range(T)]
        wq = matrix(n_embd, n_embd)
        wk = matrix(n_embd, n_embd)
        wv = matrix(n_embd, n_embd)
        wo = matrix(n_embd, n_embd)
        out = bidirectional_attention(x_list, wq, wk, wv, wo, n_head=n_head)
        loss = sum(sum(xi for xi in pos) for pos in out)
        loss.backward()
        for row in wq:
            for p in row:
                self.assertIsNotNone(p.grad)

    def test_bidir_attn_different_positions(self):
        n_embd, n_head = 4, 2
        T = 3
        x_list = [[Value(random.gauss(0, 0.5)) for _ in range(n_embd)] for _ in range(T)]
        wq = matrix(n_embd, n_embd)
        wk = matrix(n_embd, n_embd)
        wv = matrix(n_embd, n_embd)
        wo = matrix(n_embd, n_embd)
        out = bidirectional_attention(x_list, wq, wk, wv, wo, n_head=n_head)
        for t in range(T):
            self.assertEqual(len(out[t]), n_embd)


class TestEncoderBlock(unittest.TestCase):
    def test_encoder_block_forward(self):
        n_embd = 6
        T = 3
        x_list = [[Value(random.gauss(0, 0.1)) for _ in range(n_embd)] for _ in range(T)]
        wq = matrix(n_embd, n_embd)
        wk = matrix(n_embd, n_embd)
        wv = matrix(n_embd, n_embd)
        wo = matrix(n_embd, n_embd)
        w1 = matrix(4 * n_embd, n_embd)
        w2 = matrix(n_embd, 4 * n_embd)
        mlp_w = (w1, w2)
        out = encoder_block(x_list, rmsnorm, bidirectional_attention, relu_mlp,
                            wq, wk, wv, wo, mlp_w, n_head=3)
        self.assertEqual(len(out), T)
        self.assertEqual(len(out[0]), n_embd)

    def test_encoder_block_backward(self):
        n_embd = 6
        T = 3
        x_list = [[Value(random.gauss(0, 0.1)) for _ in range(n_embd)] for _ in range(T)]
        wq = matrix(n_embd, n_embd)
        wk = matrix(n_embd, n_embd)
        wv = matrix(n_embd, n_embd)
        wo = matrix(n_embd, n_embd)
        w1 = matrix(4 * n_embd, n_embd)
        w2 = matrix(n_embd, 4 * n_embd)
        mlp_w = (w1, w2)
        out = encoder_block(x_list, rmsnorm, bidirectional_attention, relu_mlp,
                            wq, wk, wv, wo, mlp_w, n_head=3)
        loss = sum(sum(xi for xi in pos) for pos in out)
        loss.backward()
        for row in wq:
            for p in row:
                self.assertIsNotNone(p.grad)

    def test_encoder_block_trains_stable(self):
        random.seed(0)
        n_embd, n_head = 8, 4
        T = 4
        steps = 20
        wq = matrix(n_embd, n_embd, std=0.05)
        wk = matrix(n_embd, n_embd, std=0.05)
        wv = matrix(n_embd, n_embd, std=0.05)
        wo = matrix(n_embd, n_embd, std=0.05)
        w1 = matrix(4 * n_embd, n_embd, std=0.05)
        w2 = matrix(n_embd, 4 * n_embd, std=0.05)
        wte = matrix(8, n_embd, std=0.05)
        mlp_w = (w1, w2)
        params = [p for m in [wq, wk, wv, wo, w1, w2, wte] for row in m for p in row]
        doc = "abacabad"
        uchars = sorted(set(doc))
        history = []
        for step in range(steps):
            input_ids = [uchars.index(c) for c in doc[:T]]
            x_list = [wte[tid] for tid in input_ids]
            out = encoder_block(x_list, rmsnorm, bidirectional_attention, relu_mlp,
                                wq, wk, wv, wo, mlp_w, n_head=n_head)
            losses = []
            for i in range(T):
                target = wte[input_ids[i]]
                for j in range(n_embd):
                    diff = (out[i][j] - target[j]) ** 2
                    losses.append(diff)
            loss = sum(losses) / len(losses)
            loss.backward()
            lr = 0.05 * (1 - step / steps)
            for p in params:
                p.data -= lr * p.grad
                p.grad = 0
            history.append(loss.data)
        self.assertTrue(all(math.isfinite(v) for v in history),
                        "Encoder training produced non-finite loss")


if __name__ == "__main__":
    unittest.main()
