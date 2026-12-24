"""Uretilen PyTorch kodu ile uretilen saf Python kodunun ayni modeli tanimladigini dogrular.

Saf Python modelin agirliklari PyTorch modeline kopyalanir; logit'ler ve gradyanlar esit
olmalidir. Saf Python tokenlari KV cache ile tek tek, PyTorch ise diziyi maske ile topluca
isler; dolayisiyla test cache, maske ve dongu mantigini da karsilastirir.

torch yoksa atlanir. Calistir: python3 -m pytest tests/test_pytorch_parity.py -v
"""
import re
import unittest

try:
    import torch
except ImportError:
    torch = None

from tests.codegen_utils import SMALL, execute, generate, requires_node

TOKENS = [0, 2, 1, 1, 3, 0]
TARGETS = [2, 1, 1, 3, 0, 2]
BASE = {"n_embd": 16, "n_head": 4}
CASES = {
    "mha_learned_pos": {},
    "gqa_rope": {"attn_type": "grouped_query_attention", "n_kv_groups": 2, "pos_type": "rope"},
    "mqa_ntk_rope": {"attn_type": "multi_query_attention", "pos_type": "ntk_rope"},
    "alibi_glu": {"pos_type": "alibi", "mlp_type": "glu"},
    "relbias_geglu_layernorm": {"pos_type": "relative_position_bias", "mlp_type": "geglu", "norm_type": "layernorm"},
    "relu_layernorm": {"mlp_type": "relu", "norm_type": "layernorm"},
    "parallel_mqa": {"residual_type": "parallel", "attn_type": "multi_query_attention", "pos_type": "rope", "norm_type": "layernorm"},
    "gelu_post_norm": {"mlp_type": "gelu", "norm_pos": "post"},
    "qk_pre_nope": {"qk_norm": "pre_rope", "pos_type": "rope", "nope_interval": 2},
    "qk_post_tied": {"qk_norm": "post_rope", "pos_type": "ntk_rope", "tie_embeddings": "on"},
    "sliding_mixed": {"sliding_window": 2, "full_attn_interval": 2, "pos_type": "rope"},
    "mla_moe": {"attn_type": "multi_head_latent_attention", "mla_latent_dim": 6, "pos_type": "rope", "mlp_type": "moe",
                "n_experts": 4, "n_active_experts": 2, "n_shared_experts": 1},
    "loop_plain": {"loop_count": 3, "pos_type": "rope", "norm_pos": "sandwich"},
    "loop_add": {"loop_count": 3, "loop_prelude": 1, "loop_inject": "add", "pos_type": "rope"},
    "loop_concat": {"loop_count": 3, "loop_prelude": 1, "loop_coda": 1, "loop_inject": "concat", "norm_pos": "sandwich_residual"},
    "loop_gate": {"loop_count": 4, "loop_exit": "gate", "norm_pos": "sandwich", "pos_type": "rope", "exit_threshold": 0.6},
}
RENAMES = [(r"^mlp_wg$", "mlp.w_gate"), (r"^mlp_wu$", "mlp.w_up"), (r"^mlp_wd$", "mlp.w_down"), (r"^mlp_w([12])$", r"mlp.w\1"),
           (r"^attn_(\w+)$", r"attn.\1"), (r"^router$", "mlp.router")]
TOK = "char_tokenizer"
CHAINS = {
    "gpt2": {"preset": "gpt2"},
    "deep_linear": {"preset": "deep_linear"},
    "mixed_attention": {"chain": [TOK, "embedding", "relative_position_bias", "rmsnorm", "grouped_query_attention", "attention", "geglu", "output"],
                        "nodes": {"4": {"n_head": 4, "n_kv_groups": 2}, "5": {"n_head": 2}}},
    "mla_moe_skip": {"chain": [TOK, "embedding", "rope", "rmsnorm", "multi_head_latent_attention", "residual_add", "moe", "output"],
                     "edges": [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [1, 5, 2], [5, 6], [6, 7]]},
}
EXPERT = {"wg": "w_gate", "wu": "w_up", "wd": "w_down"}


def torch_name(name):
    m = re.match(r"^(expert|shared)(\d+)_(w[gud])$", name)
    if m:
        return f"mlp.{'experts' if m[1] == 'expert' else 'shared'}.{m[2]}.{EXPERT[m[3]]}"
    for pattern, repl in RENAMES:
        if re.match(pattern, name):
            return re.sub(pattern, repl, name)
    raise KeyError(name)


def paired_weights(sd, chain=False):
    """(saf Python matrisi, PyTorch parametre adi) ciftleri."""
    pairs = [(mat, {"rel_bias": "rel_bias", "exit_bias": "exit_gate.bias"}.get(name, name + ".weight"))
             for name, mat in sd.items() if name != "layers"]
    for li, layer in enumerate(sd["layers"]):
        for name, mat in layer.items():
            if chain:  # tekil node'lar: layers.N dogrudan attention/MLP/linear modulu
                part = "" if name == "linear_w" else torch_name(name).split(".", 1)[1] + "."
                pairs.append((mat, f"layers.{li}.{part}weight"))
            else:
                pairs.append((mat, f"blocks.{li}.{torch_name(name)}.weight"))
    return pairs


def data(mat, attr="data"):
    return torch.tensor([[getattr(p, attr) for p in row] for row in mat], dtype=torch.float64)


@unittest.skipIf(torch is None, "torch gerekli")
@requires_node
class TestPyTorchParity(unittest.TestCase):
    def load(self, preset=None, block=None, n_layer=2, **req):
        cfg = {**SMALL, **BASE, "n_layer": n_layer}
        req = {"preset": preset, "block": {"n_head": 4, **(block or {})}, "cfg": cfg, **req}
        py, pt = generate({**req, "kind": "py"}, {**req, "kind": "pt"})
        self.assertEqual(py["errors"], [])
        ns, _ = execute(py["code"])
        pt_ns, _ = execute(pt["code"])
        self.assertEqual(pt_ns["vocab_size"], ns["vocab_size"])
        model = pt_ns["model"].double().eval()
        model.zero_grad()  # uretilen script egitim yapti
        params = dict(model.named_parameters())
        used = set()
        with torch.no_grad():
            for name, p in params.items():  # saf Python normlarinin ogrenilen agirligi yok
                if "norm" in name:
                    p.fill_(0.0 if name.endswith("bias") else 1.0)
            for mat, name in paired_weights(ns["state_dict"], chain="layers.0.weight" in params or not hasattr(model, "blocks")):
                if name not in params and name == "lm_head.weight":
                    continue  # bagli embedding
                params[name].copy_(data(mat).reshape(params[name].shape))
                used.add(name)
        leftover = [n for n in params if n not in used and "norm" not in n]
        self.assertEqual(leftover, [], "saf Python'da karsiligi olmayan PyTorch agirligi")
        return ns, pt_ns, model, params

    def test_decoder_logits_and_gradients_match(self):
        for case, block in CASES.items():
            with self.subTest(case):
                ns, pt_ns, model, params = self.load("modern_swiglu", block, n_layer=3 if "loop_coda" in block else 2)
                ns["clear_cache"]()
                for p in ns["params"]:
                    p.grad = 0
                idx, targets = torch.tensor([TOKENS]), torch.tensor([TARGETS])
                gated = block.get("loop_exit") == "gate"
                losses, logits = [], []
                for i, (t, y) in enumerate(zip(TOKENS, TARGETS)):
                    if gated:
                        ls, ps = ns["forward_exits"](t, i)
                        losses.append(sum(p * -ns["softmax"](l)[y].log() + 0.05 * p * (p + 1e-9).log() for l, p in zip(ls, ps)))
                    else:
                        ls = ns["forward"](t, i)
                        logits.append([v.data for v in ls])
                        losses.append(-ns["softmax"](ls)[y].log())
                if gated:
                    ns["clear_cache"]()
                    logits = [[v.data for v in ns["forward"](t, i)] for i, t in enumerate(TOKENS)]
                    loss = pt_ns["exit_loss"](*model.forward_exits(idx), targets)
                else:
                    loss = torch.nn.functional.cross_entropy(model(idx)[0], targets[0])
                torch.testing.assert_close(model(idx)[0].detach(), torch.tensor(logits, dtype=torch.float64), rtol=1e-6, atol=1e-8)
                (sum(losses) / len(losses)).backward()
                loss.backward()
                for mat, name in paired_weights(ns["state_dict"]):
                    if name in params:
                        expected = data(mat, "grad").reshape(params[name].shape)
                        actual = params[name].grad if params[name].grad is not None else torch.zeros_like(params[name])
                        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7, msg=lambda m, n=name: f"{n}: {m}")

    def test_single_node_chain_logits_match(self):
        for case, req in CHAINS.items():
            with self.subTest(case):
                ns, _, model, _ = self.load(**req)
                ns["clear_cache"]()
                expected = [[v.data for v in ns["forward"](t, i)] for i, t in enumerate(TOKENS)]
                torch.testing.assert_close(model(torch.tensor([TOKENS]))[0].detach(), torch.tensor(expected, dtype=torch.float64), rtol=1e-6, atol=1e-8)

    def test_generated_script_trains_and_generates(self):
        cases = {"decoder": {"preset": "modern_swiglu"}, "looped": {"preset": "ouro_looped"}, "chain": {"preset": "gpt2"}, "encoder": {"preset": "bert_encoder"}}
        for case, req in cases.items():
            with self.subTest(case):
                r = generate({**req, "kind": "pt", "cfg": {"n_embd": 16, "n_layer": 2, "block_size": 8, "train_steps": 30, "learning_rate": 0.01}})
                ns, out = execute(r["code"])
                h = ns["loss_history"]
                self.assertEqual((len(h), out.count("| Loss:")), (30, 30))
                self.assertLess(sum(h[-3:]), sum(h[:3]))
                self.assertTrue(ns["generate"]("ab_" if case == "encoder" else "ab", max_tokens=3).startswith("ab"))

    def test_optimizers_and_schedules_match_the_pure_python_ones(self):
        for name in ("adam", "adamw", "sgd", "rmsprop"):
            with self.subTest(name):
                cfg = {**SMALL, "optimizer": name, "lr_schedule": "cosine"}
                py, pt = generate({"preset": "deep_linear", "cfg": cfg, "kind": "py"}, {"preset": "deep_linear", "cfg": cfg, "kind": "pt"})
                (ns, _), (pt_ns, _) = execute(py["code"]), execute(pt["code"])
                self.assertEqual([ns["learning_rate"](s) for s in range(3)], [pt_ns["learning_rate"](s) for s in range(3)])
                update = py["code"].split("# optimizer adimi\n")[1].split("    loss_history")[0]
                p, weight = ns["Value"](0.5), torch.nn.Parameter(torch.tensor([0.5], dtype=torch.float64))
                state = {"params": [p], "m": [0.0], "v_opt": [0.0], "lr": 0.01}
                opt = pt_ns["make_optimizer"]([weight])
                for step, grad in enumerate([0.3, -0.2, 0.7]):
                    p.grad, weight.grad = grad, torch.tensor([grad], dtype=torch.float64)
                    exec("if True:\n" + update, {**state, "step": step})
                    for group in opt.param_groups: group["lr"] = 0.01
                    opt.step()
                    self.assertAlmostEqual(p.data, weight.item(), places=7)

    def test_encoder_logits_match(self):
        ns, _, model, _ = self.load("bert_encoder")
        ns["training"] = False
        model.eval()
        expected = [[v.data for v in row] for row in ns["forward"](TOKENS)]
        torch.testing.assert_close(model(torch.tensor([TOKENS]))[0].detach(), torch.tensor(expected, dtype=torch.float64), rtol=1e-6, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
