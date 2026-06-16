COMPONENT_META = {
    "category": "composite",
    "category_label": "Kompozit Bloklar",
    "components": [
        {
            "id": "transformer_block",
            "label": "Transformer Block",
            "description": "Kompozit: Norm->Attn->+->Norm->MLP->+. Residual otomatik. n_layer ile tekrar. No-code icin ideal.",
            "inputs": 1,
            "outputs": 1,
            "params": ["norm_type", "attn_type", "mlp_type", "pos_type", "n_head", "n_kv_groups"]
        }
    ]
}
