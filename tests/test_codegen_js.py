"""codegen.js'in GERCEK ciktisini calistiran testler.

Diger smoke testler python_core/components altindaki referans kopyalari dener;
buradakiler tarayicidaki kod ureticisini Node ile calistirip uretilen Python'u kosar.

Calistir: python3 -m pytest tests/test_codegen_js.py -v
"""
import math
import unittest

from tests.codegen_utils import build, execute, generate, requires_node, run_tokens, SMALL


def close(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b)) and len(a) == len(b)


def copy_weights(source, target):
    for source_row, target_row in zip(source, target):
        for a, b in zip(source_row, target_row):
            b.data = a.data


def grad_sum(matrix):
    return sum(abs(p.grad) for row in matrix for p in row)


def backward_on(ns, tokens):
    """Tek bir dizi icin loss gradyanlarini hesaplar (optimizer adimi yok)."""
    ns["clear_cache"]()
    for p in ns["params"]:
        p.grad = 0
    losses = []
    for i, t in enumerate(tokens[:-1]):
        probs = ns["softmax"](ns["forward"](t, i))
        losses.append(-probs[tokens[i + 1]].log())
    (sum(losses) / len(losses)).backward()


@requires_node
class TestExistingDefects(unittest.TestCase):
    def test_single_node_chain_trains_attention_and_mlp(self):
        ns = build("gpt2")
        backward_on(ns, [0, 1, 2, 0])
        for layer in ns["state_dict"]["layers"]:
            for name, mat in layer.items():
                self.assertGreater(grad_sum(mat), 0, f"{name} gradyan almiyor")

    def test_chain_linear_node_has_its_own_weights(self):
        ns = build("deep_linear")
        backward_on(ns, [0, 1, 2, 0])
        layers = ns["state_dict"]["layers"]
        self.assertEqual(len([l for l in layers if "linear_w" in l]), 2)
        for layer in layers:
            for name, mat in layer.items():
                self.assertGreater(grad_sum(mat), 0, f"{name} gradyan almiyor")

    def test_two_attention_nodes_do_not_share_a_cache(self):
        ns = build(chain=["char_tokenizer", "embedding", "attention", "attention", "output"])
        run_tokens(ns, [0, 1, 2])
        self.assertEqual([len(v) for v in ns["keys"].values()], [3, 3])

    def test_encoder_residual_adds_vectors(self):
        # Cikis projeksiyonlari sifirsa blok birim fonksiyon olmali: cikti = lm_head(norm(embedding))
        ns = build("bert_encoder")
        for layer in ns["state_dict"]["layers"]:
            for name in ("attn_wo", "mlp_w2"):
                for row in layer[name]:
                    for p in row:
                        p.data = 0.0
        sd = ns["state_dict"]
        emb = [a + b + c for a, b, c in zip(sd["wte"][1], sd["wpe"][0], sd["wte_type"][0])]
        expected = [v.data for v in ns["linear"](ns["layernorm"](emb), sd["lm_head"])]
        self.assertTrue(close([v.data for v in ns["forward"]([1])[0]], expected))

    def test_deep_model_does_not_hit_recursion_limit(self):
        ns = build("modern_swiglu", cfg={"n_layer": 12, "n_embd": 16})
        self.assertIn("Adim  1", ns["_out"])

    def test_layernorm_gradient_includes_the_mean(self):
        ns = build("gpt2")
        Value = ns["Value"]
        x = [Value(1.0), Value(2.0), Value(4.0)]
        (ns["layernorm"](x)[0]).backward()
        # LayerNorm sabit kaydirmaya duyarsizdir: gradyanlarin toplami 0 olmali
        self.assertAlmostEqual(sum(v.grad for v in x), 0.0, places=9)


@requires_node
class TestPositionTypes(unittest.TestCase):
    def last_logits_for_both_orders(self, block, n_layer=1):
        ns = build("modern_swiglu", block=block, cfg={"n_layer": n_layer})
        self.assertNotIn("wpe", ns["state_dict"], "ogrenilen pozisyon tablosu bu secimlerde olmamali")
        return run_tokens(ns, [0, 1, 2])[-1], run_tokens(ns, [1, 0, 2])[-1]

    def test_each_position_type_makes_attention_order_aware(self):
        for pos in ("rope", "ntk_rope", "alibi", "relative_position_bias"):
            with self.subTest(pos=pos):
                a, b = self.last_logits_for_both_orders({"pos_type": pos})
                self.assertFalse(close(a, b, 1e-7), f"{pos} etkisiz")

    def test_nope_layer_ignores_order(self):
        a, b = self.last_logits_for_both_orders({"pos_type": "rope", "nope_interval": 1})
        self.assertTrue(close(a, b))

    def test_nope_interval_only_skips_every_nth_layer(self):
        ns = build("modern_swiglu", block={"pos_type": "rope", "nope_interval": 3}, cfg={"n_layer": 6})
        self.assertEqual([ns["uses_rope"](li) for li in range(6)], [True, True, False, True, True, False])

    def test_rope_depends_only_on_relative_position(self):
        ns = build("modern_swiglu", block={"pos_type": "rope"})
        self.assertTrue(close(run_tokens(ns, [0, 1, 2])[-1], run_tokens(ns, [0, 1, 2], start=9)[-1]))
        self.assertNotIn("wpe", ns["state_dict"])

    def test_ntk_alpha_scales_the_rope_base(self):
        ns = build("modern_swiglu", block={"pos_type": "ntk_rope", "rope_alpha": 1000}, cfg={"n_embd": 16})
        self.assertAlmostEqual(ns["rope_base"], 10000 * 1000 ** (8 / 6), places=3)

    def test_relative_bias_is_trained(self):
        ns = build("modern_swiglu", block={"pos_type": "relative_position_bias"})
        backward_on(ns, [0, 1, 2, 0])
        self.assertGreater(grad_sum(ns["state_dict"]["rel_bias"]), 0)

    def test_standalone_rope_node_affects_its_chain(self):
        ns = build(chain=["char_tokenizer", "embedding", "rope", "attention", "output"])
        self.assertTrue(close(run_tokens(ns, [0, 1, 2])[-1], run_tokens(ns, [0, 1, 2], start=5)[-1]))
        # Norm'suz zincirde degerler cok kucuk; sirasiz attention'da fark tam 0 olurdu
        self.assertFalse(close(run_tokens(ns, [0, 1, 2])[-1], run_tokens(ns, [1, 0, 2])[-1], 1e-13))


@requires_node
class TestAttentionOptions(unittest.TestCase):
    def test_qk_norm_order_matters_and_bounds_logits(self):
        code = {k: generate({"preset": "modern_swiglu", "cfg": SMALL, "block": {"pos_type": "rope", "qk_norm": k}})["code"]
                for k in ("none", "pre_rope", "post_rope")}
        self.assertEqual(len(set(code.values())), 3)
        for kind in ("pre_rope", "post_rope"):
            ns, _ = execute(code[kind])
            run_tokens(ns, [0, 1, 2])
            for k in ns["keys"][0]:
                for head in k:
                    self.assertAlmostEqual(sum(v.data ** 2 for v in head) / len(head), 1.0, delta=0.05)

    def test_sliding_window_hides_old_tokens(self):
        ns = build("modern_swiglu", block={"pos_type": "rope", "sliding_window": 2})
        self.assertTrue(close(run_tokens(ns, [0, 1, 2])[-1], run_tokens(ns, [2, 1, 2])[-1]))
        self.assertFalse(close(run_tokens(ns, [0, 1, 2])[-1], run_tokens(ns, [0, 0, 2])[-1], 1e-7))

    def test_full_attention_interval_restores_global_view(self):
        ns = build("modern_swiglu", block={"pos_type": "rope", "sliding_window": 2, "full_attn_interval": 2}, cfg={"n_layer": 2})
        self.assertEqual([ns["is_sliding"](li) for li in range(2)], [True, False])
        self.assertFalse(close(run_tokens(ns, [0, 1, 2])[-1], run_tokens(ns, [2, 1, 2])[-1], 1e-7))

    def test_mla_caches_only_the_latent(self):
        ns = build("modern_swiglu", block={"attn_type": "multi_head_latent_attention", "pos_type": "rope", "mla_latent_dim": 3},
                   cfg={"n_embd": 16})
        run_tokens(ns, [0, 1])
        self.assertEqual(len(ns["values"][0][0]), 3)
        self.assertEqual(len(ns["keys"][0][0]), 4)  # head_dim 8 -> 4 boyutlu paylasilan RoPE anahtari

    def test_mla_trains_every_weight(self):
        ns = build("modern_swiglu", block={"attn_type": "multi_head_latent_attention", "pos_type": "rope"}, cfg={"n_embd": 16})
        backward_on(ns, [0, 1, 2, 0])
        self.assertIn("attn_wdkv", ns["state_dict"]["layers"][0])
        for name, mat in ns["state_dict"]["layers"][0].items():
            self.assertGreater(grad_sum(mat), 0, f"{name} gradyan almiyor")


@requires_node
class TestMoE(unittest.TestCase):
    BLOCK = {"mlp_type": "moe", "n_experts": 4, "n_active_experts": 2, "n_shared_experts": 1}

    def test_only_selected_and_shared_experts_run(self):
        ns = build("modern_swiglu", block=self.BLOCK)
        ns["clear_cache"]()
        for p in ns["params"]:
            p.grad = 0
        ns["forward"](0, 0)[0].backward()
        layer = ns["state_dict"]["layers"][0]
        used = [e for e in range(4) if grad_sum(layer[f"expert{e}_wd"]) > 0]
        self.assertEqual(len(used), 2)
        self.assertGreater(grad_sum(layer["shared0_wd"]), 0)
        self.assertGreater(grad_sum(layer["router"]), 0)

    def test_standalone_moe_and_mla_nodes_work_in_a_chain(self):
        ns = build(chain=["char_tokenizer", "embedding", "rmsnorm", "multi_head_latent_attention", "rmsnorm", "moe", "output"],
                   cfg={"n_embd": 16})
        self.assertTrue(all(math.isfinite(v) for v in run_tokens(ns, [0, 1])[-1]))


@requires_node
class TestNormAndTying(unittest.TestCase):
    def test_every_norm_placement_generates_a_distinct_model(self):
        codes = {generate({"preset": "modern_swiglu", "cfg": SMALL, "block": {"norm_pos": p}})["code"]
                 for p in ("pre", "post", "sandwich", "sandwich_residual")}
        self.assertEqual(len(codes), 4)
        for code in codes:
            _, out = execute(code)
            self.assertIn("Adim  1", out)

    def test_tied_embeddings_are_counted_and_updated_once(self):
        tied = build("modern_swiglu", block={"tie_embeddings": "on"})
        untied = build("modern_swiglu", block={"tie_embeddings": "off"})
        self.assertIs(tied["state_dict"]["lm_head"], tied["state_dict"]["wte"])
        self.assertEqual(len(tied["params"]), len({id(p) for p in tied["params"]}))
        self.assertEqual(len(untied["params"]) - len(tied["params"]), tied["vocab_size"] * tied["n_embd"])


@requires_node
class TestLooping(unittest.TestCase):
    def test_looping_adds_depth_without_parameters(self):
        one = build("modern_swiglu", block={"loop_count": 1}, cfg={"n_layer": 2})
        four = build("modern_swiglu", block={"loop_count": 4}, cfg={"n_layer": 2})
        self.assertEqual(len(one["params"]), len(four["params"]))
        self.assertEqual((len(one["keys"]), len(four["keys"])), (2, 8))

    def test_each_loop_and_layer_has_its_own_cache_slot(self):
        ns = build("modern_swiglu", block={"loop_count": 3, "loop_prelude": 1, "loop_coda": 1}, cfg={"n_layer": 4})
        run_tokens(ns, [0, 1])
        self.assertEqual([len(v) for v in ns["keys"].values()], [2] * (1 + 3 * 2 + 1))

    def test_loop_equals_an_unrolled_stack_with_copied_weights(self):
        looped = build("modern_swiglu", block={"pos_type": "rope", "loop_count": 3, "loop_prelude": 0}, cfg={"n_layer": 1})
        stack = build("modern_swiglu", block={"pos_type": "rope"}, cfg={"n_layer": 3})
        for name in ("wte", "lm_head"):
            copy_weights(looped["state_dict"][name], stack["state_dict"][name])
        for layer in stack["state_dict"]["layers"]:
            for name, mat in layer.items():
                copy_weights(looped["state_dict"]["layers"][0][name], mat)
        self.assertTrue(close(run_tokens(looped, [0, 1, 2])[-1], run_tokens(stack, [0, 1, 2])[-1]))

    def test_input_injection_modes(self):
        base = {"loop_count": 3, "loop_prelude": 1}
        sizes = {}
        for mode in ("none", "add", "concat"):
            ns = build("modern_swiglu", block={**base, "loop_inject": mode}, cfg={"n_layer": 2})
            sizes[mode] = len(ns["params"])
            backward_on(ns, [0, 1, 2, 0])
            if mode == "concat":
                self.assertGreater(grad_sum(ns["state_dict"]["loop_adapter"]), 0)
        self.assertEqual(sizes["add"], sizes["none"])
        self.assertEqual(sizes["concat"] - sizes["none"], 8 * 16)

    def test_exit_gate_distribution_and_threshold(self):
        block = {"loop_count": 4, "loop_exit": "gate", "exit_threshold": 1}
        ns = build("modern_swiglu", block=block)
        ns["clear_cache"]()
        logits, probs = ns["forward_exits"](0, 0)
        self.assertEqual((len(logits), len(probs)), (4, 4))
        self.assertAlmostEqual(sum(p.data for p in probs), 1.0, places=9)
        first, last = [v.data for v in logits[0]], [v.data for v in logits[-1]]
        self.assertTrue(close(run_tokens(ns, [0])[0], last))
        ns["exit_threshold"] = 0.0
        self.assertTrue(close(run_tokens(ns, [0])[0], first))

    def test_exit_gate_is_trained_by_the_generated_loop(self):
        code = generate({"preset": "modern_swiglu", "cfg": SMALL, "block": {"loop_count": 3, "loop_exit": "gate"}})["code"]
        before, _ = execute(code.replace("p.data -= lr", "p.data -= 0 * lr"))
        after, _ = execute(code)
        gate = lambda ns: [p.data for p in ns["state_dict"]["exit_gate"][0]]
        self.assertFalse(close(gate(before), gate(after)))


@requires_node
class TestValidation(unittest.TestCase):
    CASES = {
        "loop katman": ({"loop_count": 2, "loop_prelude": 1, "loop_coda": 1}, {"n_layer": 2}),
        "cikis kapisi": ({"loop_count": 2, "loop_exit": "gate", "loop_coda": 1}, {"n_layer": 3}),
        "aktif uzman": ({"mlp_type": "moe", "n_experts": 2, "n_active_experts": 3}, {}),
        "RoPE": ({"pos_type": "rope", "n_head": 8}, {"n_embd": 8, "n_head": 8}),
        "GQA": ({"attn_type": "grouped_query_attention", "n_head": 4, "n_kv_groups": 3}, {"n_head": 4}),
    }

    def test_invalid_settings_are_reported_instead_of_generating_broken_code(self):
        for text, (block, cfg) in self.CASES.items():
            with self.subTest(text):
                for kind in ("py", "pt"):
                    r = generate({"preset": "modern_swiglu", "block": block, "cfg": {**SMALL, **cfg}, "kind": kind})
                    self.assertTrue(any(text in e for e in r["errors"]), r["errors"])
                    self.assertTrue(r["code"].startswith("# HATA"), r["code"][:80])

    def test_valid_presets_have_no_errors(self):
        for name in NEW_PRESETS + OLD_PRESETS:
            with self.subTest(name):
                self.assertEqual(generate({"preset": name})["errors"], [])

    def assert_error(self, text, **req):
        for kind in ("py", "pt"):
            r = generate({**req, "kind": kind})
            self.assertTrue(any(text in e for e in r["errors"]), r["errors"])
            self.assertTrue(r["code"].startswith("# HATA"), r["code"][:80])

    def test_unknown_values_from_old_saves_are_errors(self):
        for block in ({"attn_type": "bidirectional_attention"}, {"pos_type": "two_d_positional_encoding"}, {"norm_type": "batchnorm"}):
            with self.subTest(block):
                self.assert_error("desteklenmiyor", preset="modern_swiglu", block=block)

    def test_canvas_problems_are_errors(self):
        tok = "char_tokenizer"
        cases = {
            "yalnizca bir": [tok, "embedding", "transformer_block", "transformer_block", "output"],
            "tek basina": [tok, "embedding", "transformer_block", "swiglu", "output"],
            "ikinci girisi": [tok, "embedding", "attention", "residual_add", "output"],
            "Embedding": [tok, "transformer_block", "output"],
            "LM Head": [tok, "embedding", "transformer_block"],
        }
        for text, chain in cases.items():
            with self.subTest(text):
                self.assert_error(text, chain=chain)
        self.assert_error("Dairesel", chain=[tok, "embedding", "rmsnorm", "attention", "output"],
                          edges=[[0, 1], [1, 2], [2, 3], [3, 2], [3, 4]])

    def test_wiring_mistakes_are_errors(self):
        tok = "char_tokenizer"
        self.assert_error("Tokenizer", chain=["embedding", "attention", "output"])
        self.assert_error("yalnizca Embedding", chain=[tok, "embedding", "residual_add", "output"], edges=[[0, 1], [1, 2], [0, 2, 2], [2, 3]])
        self.assert_error("birden fazla", chain=[tok, "embedding", "rmsnorm", "attention", "output"],
                          edges=[[0, 1], [1, 2], [2, 3], [1, 3], [3, 4]])
        self.assert_error("desteklenmiyor", chain=[tok, "embedding", "eski_node", "output"])

    def test_meaningless_numbers_are_errors(self):
        for cfg in ({"n_embd": 0}, {"block_size": 0}, {"learning_rate": 0}, {"train_steps": 0}, {"n_layer": 0}):
            with self.subTest(cfg):
                self.assert_error(next(iter(cfg)), preset="modern_swiglu", cfg=cfg)
        self.assert_error("merge_count", preset="modern_swiglu", nodes={"0": {"merge_count": -1}})

    def test_ineffective_choices_warn(self):
        r = generate({"chain": ["char_tokenizer", "embedding", "rope", "relu", "output"], "cfg": {"n_layer": 3}})
        self.assertEqual(r["errors"], [])
        for text in ("n_layer", "Attention yok", "etkisiz"):
            self.assertTrue(any(text in w for w in r["warnings"]), (text, r["warnings"]))

    def test_unconnected_nodes_are_left_out_with_a_warning(self):
        chain = ["char_tokenizer", "embedding", "attention", "output", "swiglu"]
        r = generate({"chain": chain, "edges": [[0, 1], [1, 2], [2, 3]]})
        self.assertEqual(r["errors"], [])
        self.assertNotIn("swiglu_mlp", r["code"])
        self.assertTrue(any("baglantisiz" in w for w in r["warnings"]), r["warnings"])


@requires_node
class TestCanvasGraph(unittest.TestCase):
    NODES = ["char_tokenizer", "embedding", "rmsnorm", "attention", "residual_add", "output"]
    EDGES = [[1, 4, 2], [0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]  # skip baglantisi bilerek once cizildi

    def test_residual_uses_its_real_inputs_in_any_drawing_order(self):
        r = generate({"chain": self.NODES, "edges": self.EDGES, "cfg": SMALL})
        ns, _ = execute(r["code"])
        for row in ns["state_dict"]["layers"][0]["attn_wo"]:
            for p in row:
                p.data = 0.0
        sd = ns["state_dict"]
        emb = [a + b for a, b in zip(sd["wte"][1], sd["wpe"][0])]
        self.assertTrue(close(run_tokens(ns, [1])[0], [v.data for v in ns["linear"](emb, sd["lm_head"])]))

    def test_config_n_head_change_reaches_the_nodes(self):
        r = generate({"preset": "modern_swiglu", "cfg": {"n_embd": 16}, "change": {"n_head": 8}})
        self.assertIn("n_head = 8", r["code"])

    def test_saved_config_is_fully_restored(self):
        saved = {"n_embd": 32, "vocab_size": 99, "n_layer": 3, "block_size": 7, "n_head": 2, "n_kv_groups": 1, "learning_rate": 0.05,
                 "train_steps": 11, "optimizer": "sgd", "lr_schedule": "cosine", "warmup_steps": 3, "type_vocab_size": 4,
                 "hidden_dropout_prob": 0, "attention_probs_dropout_prob": 0.3, "initializer_range": 0.05, "layer_norm_eps": 1e-6}
        self.assertEqual(generate({"preset": "modern_swiglu", "restore": saved})["config"], saved)


@requires_node
class TestGenerateFunction(unittest.TestCase):
    def test_prompt_is_kept_and_continued(self):
        ns = build("modern_swiglu")
        text = ns["generate"]("abc", max_tokens=5, temperature=0.8)
        self.assertTrue(text.startswith("abc"), text)

    def test_learned_positions_stop_at_block_size(self):
        ns = build(chain=["char_tokenizer", "embedding", "attention", "output"])
        self.assertLessEqual(len(ns["generate"]("ab", max_tokens=50)), SMALL["block_size"])

    def test_inference_panel_uses_the_prompt(self):
        r = generate({"preset": "modern_swiglu", "cfg": SMALL, "prompt": "ab\"c"})
        ns, _ = execute(r["code"])
        exec(r["inference"], ns)
        self.assertTrue(ns["_last_generated_text"].startswith("abc"), ns["_last_generated_text"])

    def test_encoder_fills_masks_without_dropout(self):
        ns = build("bert_encoder")
        first = ns["generate"]("ab_ab")
        self.assertEqual(first, ns["generate"]("ab_ab"))
        self.assertFalse(ns["training"])
        self.assertTrue(first.startswith("ab"))

    def test_missing_dataset_uses_samples_without_writing_files(self):
        import os
        code = generate({"preset": "modern_swiglu", "cfg": SMALL})["code"]
        name = "olmayan_veri.txt"
        ns, out = execute(code, dataset=name)
        self.assertIn("UYARI", out)
        self.assertFalse(os.path.exists(name))


@requires_node
class TestTokenizerNodes(unittest.TestCase):
    PARAMS = {"char_tokenizer": {}, "bpe_tokenizer": {"merge_count": 3}, "wordpiece_tokenizer": {"merge_count": 3},
              "unigram_tokenizer": {"vocab_size": 6}, "sentencepiece_tokenizer": {"vocab_size": 6},
              "tiktoken_tokenizer": {"merge_count": 3}, "word_tokenizer": {"vocab_size": 4}}

    def test_every_tokenizer_node_uses_its_settings_and_round_trips(self):
        for name, params in self.PARAMS.items():
            with self.subTest(name):
                r = generate({"chain": [name, "embedding", "linear", "output"], "nodes": {"0": params}, "cfg": SMALL})
                ns, _ = execute(r["code"])
                for doc in ns["docs"]:
                    self.assertEqual(ns["tok"].decode(ns["tok"].encode(doc)), doc)
                for key, value in params.items():
                    self.assertIn(f"{key}={value}", r["code"])
                expected = {"merge_count": 256 + 3 if name == "tiktoken_tokenizer" else None, "vocab_size": params.get("vocab_size")}
                for key in params:
                    if expected[key] and name != "word_tokenizer":
                        self.assertEqual(len(ns["tok"].vocab), expected[key])


@requires_node
class TestTrainingSettings(unittest.TestCase):
    def test_learning_rate_schedules(self):
        expected = {"constant": [1, 1, 1, 1], "linear": [1, .75, .5, .25], "cosine": [1, .853553, .5, .146447],
                    "warmup_cosine": [.5, 1, 1, .5], "step_decay": [1, .5, .25, .125]}
        for name, values in expected.items():
            with self.subTest(name):
                ns = build("modern_swiglu", cfg={"lr_schedule": name, "learning_rate": 0.01, "train_steps": 4, "warmup_steps": 2})
                got = [ns["learning_rate"](s) / 0.01 for s in range(4)]
                self.assertTrue(close(got, values, 1e-5), got)

    def test_every_optimizer_reduces_the_loss(self):
        for name in ("adam", "adamw", "sgd", "rmsprop"):
            with self.subTest(name):
                ns = build("modern_swiglu", cfg={"optimizer": name, "train_steps": 24, "learning_rate": 0.03 if name == "sgd" else 0.01})
                h = ns["loss_history"]
                self.assertLess(sum(h[-3:]), sum(h[:3]))

    def test_parallel_residual_shares_one_norm(self):
        ns = build("modern_swiglu", block={"residual_type": "parallel", "pos_type": "rope"})
        sd, layer = ns["state_dict"], ns["state_dict"]["layers"][0]
        ns["clear_cache"]()
        x = sd["wte"][1]
        h = ns["rmsnorm"](x)
        attn = ns["multi_head_attention"](h, layer["attn_wq"], layer["attn_wk"], layer["attn_wv"], layer["attn_wo"], ns["keys"], ns["values"], 0, 0)
        mlp = ns["swiglu_mlp"](h, layer["mlp_wg"], layer["mlp_wu"], layer["mlp_wd"])
        expected = ns["linear"](ns["rmsnorm"]([a + b + c for a, b, c in zip(x, attn, mlp)]), sd["lm_head"])
        self.assertTrue(close(run_tokens(ns, [1])[0], [v.data for v in expected]))


OLD_PRESETS = ["gpt2", "modern_swiglu", "deep_linear", "llama3_gqa", "mistral_gqa", "palm_parallel", "bloom_alibi",
               "t5_unigram", "bert_encoder"]
NEW_PRESETS = ["hy_mt15", "qwen3", "gpt_oss", "smollm3", "deepseek_v3", "ouro_looped", "huginn_looped"]


@requires_node
class TestPresets(unittest.TestCase):
    TINY = {"n_embd": 16, "block_size": 4, "train_steps": 2}

    def check(self, name):
        r = generate({"preset": name, "cfg": self.TINY})
        ns, out = execute(r["code"])
        self.assertEqual(len(ns["loss_history"]), 2)
        self.assertTrue(all(math.isfinite(l) for l in ns["loss_history"]), out)
        self.assertTrue(all(math.isfinite(p.data) for p in ns["params"]))
        return r, ns

    def test_presets_train_and_stats_match(self):
        for name in OLD_PRESETS + NEW_PRESETS:
            with self.subTest(name):
                _, ns = self.check(name)
                r = generate({"preset": name, "cfg": {**self.TINY, "vocab_size": ns["vocab_size"]}})
                self.assertEqual(int(r["params"]), len(ns["params"]))

    def test_no_vision_leftovers(self):
        import glob, os, re
        root = os.path.join(os.path.dirname(__file__), "..")
        for pattern in ("web_ui/**/*.*", "python_core/**/*.py", "docs/recommendations.md", "README.md"):
            for path in glob.glob(os.path.join(root, pattern), recursive=True):
                with open(path, encoding="utf-8") as f:
                    found = re.findall(r"(?i)vision|patch_emb|\bViT\b|whisper|gorsel|görsel|two_d_|\bCNN", f.read())
                self.assertEqual(found, [], path)

    def test_every_preset_is_selectable(self):
        import os
        with open(os.path.join(os.path.dirname(__file__), "..", "web_ui", "index.html"), encoding="utf-8") as f:
            page = f.read()
        for name in OLD_PRESETS + NEW_PRESETS:
            self.assertIn(f'<option value="{name}">', page)

    def test_clicking_a_setting_on_the_node_changes_the_generated_model(self):
        r = generate({"preset": "modern_swiglu", "click": "mlp_type"})
        self.assertIn('data-param="mlp_type">relu<', r["html"])
        self.assertIn("relu_mlp(x", r["code"])

    def test_preset_node_shows_its_special_settings(self):
        html = generate({"preset": "ouro_looped"})["html"]
        self.assertIn('data-param="loop_count"', html)
        self.assertNotIn('data-param="n_experts"', html)
        self.assertIn('data-param="qk_norm"', generate({"preset": "hy_mt15"})["html"])


if __name__ == "__main__":
    unittest.main()
