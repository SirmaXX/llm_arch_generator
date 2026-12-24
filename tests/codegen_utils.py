"""codegen.js'in urettigi kodu testlerde calistirmak icin yardimcilar."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest

HARNESS = os.path.join(os.path.dirname(__file__), "codegen_harness.js")
SMALL = {"n_embd": 8, "n_layer": 1, "n_head": 2, "n_kv_groups": 1, "block_size": 6, "train_steps": 1}

_DATASET = os.path.join(tempfile.gettempdir(), f"llm_arch_test_{os.getpid()}.txt")


def requires_node(cls):
    return unittest.skipIf(shutil.which("node") is None, "node gerekli")(cls)


def generate(*requests):
    """Istekleri tek node surecinde isler; tek istekte dogrudan sonucu dondurur."""
    proc = subprocess.run(["node", HARNESS], input=json.dumps(requests), capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    results = json.loads(proc.stdout)
    for r in results:
        if "exception" in r:
            raise RuntimeError(r["exception"])
    return results[0] if len(results) == 1 else results


def execute(code, dataset=None):
    """Uretilen kodu calistirir, (isim alani, konsol ciktisi) dondurur."""
    with open(_DATASET, "w", encoding="utf-8") as f:
        f.write("abcab\ncabba\nbcaac\n")
    os.environ["LLM_DATASET"] = dataset or _DATASET
    ns = {"__name__": "generated"}
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(code, "generated.py", "exec"), ns)
    finally:
        os.environ.pop("LLM_DATASET", None)
        os.unlink(_DATASET)
    return ns, out.getvalue()


def build(preset="modern_swiglu", block=None, cfg=None, chain=None, edges=None):
    """Kucuk bir model uretip 1 adim egitir ve isim alanini dondurur."""
    cfg = {**SMALL, **(cfg or {})}
    # Blok kendi n_head degerini tasir; testlerde config ile ayni olsun
    req = {"block": {"n_head": cfg["n_head"], **(block or {})}, "cfg": cfg}
    if chain:  # tekil attention node'lari da config'teki n_head'i kullansin
        attention = {str(i): {"n_head": cfg["n_head"], "n_kv_groups": cfg["n_kv_groups"]} for i, t in enumerate(chain) if "attention" in t}
        req.update({"chain": chain, "nodes": attention, **({"edges": edges} if edges else {})})
    else:
        req["preset"] = preset
    result = generate(req)
    ns, out = execute(result["code"])
    ns["_result"], ns["_out"] = result, out
    return ns


def run_tokens(ns, tokens, start=0):
    """Token dizisini KV cache ile isler, her pozisyonun logit'lerini dondurur."""
    ns["clear_cache"]()
    return [[v.data for v in ns["forward"](t, start + i)] for i, t in enumerate(tokens)]
