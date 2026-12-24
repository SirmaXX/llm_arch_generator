"""Manifest / registry tutarlilik testleri.

components/*.py icindeki COMPONENT_META'dan uretilen registry'nin
beklenen node'lari ve CYCLE_PARAMS'i icerdigini dogrular.

Calistir: python3 -m unittest tests.test_manifest -v
"""
import os
import re
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
REGISTRY_JS = os.path.join(ROOT, "web_ui", "js", "components_registry.js")


class TestManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(REGISTRY_JS, encoding="utf-8") as f:
            cls.src = f.read()

    def test_generated_files_are_up_to_date(self):
        sys.path.insert(0, os.path.join(ROOT, "python_core"))
        import generate_manifest
        for path, content in generate_manifest.build_files().items():
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), content, f"{path} eski: python3 python_core/generate_manifest.py calistirin")

    def test_registry_has_core_nodes(self):
        for node_id in [
            "char_tokenizer", "bpe_tokenizer", "wordpiece_tokenizer", "unigram_tokenizer",
            "embedding", "output", "transformer_block", "residual_add",
            "rmsnorm", "layernorm", "attention", "grouped_query_attention",
            "swiglu", "relu", "gelu", "linear",
        ]:
            self.assertIn(f'"id": "{node_id}"', self.src, f"{node_id} registry'de yok")

    def test_cycle_params_present(self):
        self.assertIn("const CYCLE_PARAMS", self.src)
        for p in ["norm_type", "attn_type", "mlp_type"]:
            self.assertIn(p, self.src)

    def test_embedding_accepts_input(self):
        # embedding tokenizer'a baglanabilmeli (inputs: 1)
        m = re.search(r'"id": "embedding".*?"inputs":\s*(\d+)', self.src, re.DOTALL)
        self.assertIsNotNone(m)
        self.assertEqual(int(m.group(1)), 1)

    def test_transformer_block_params(self):
        m = re.search(r'"id": "transformer_block".*?"params":\s*\[(.*?)\]', self.src, re.DOTALL)
        self.assertIsNotNone(m)
        for p in ["norm_type", "attn_type", "mlp_type", "n_head", "n_kv_groups"]:
            self.assertIn(p, m.group(1))


if __name__ == "__main__":
    unittest.main()
