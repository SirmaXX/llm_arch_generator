def encoder_block(x_list, norm_fn, attn_fn, mlp_fn, wq, wk, wv, wo, mlp_w, n_head=4):
    x_norm = [norm_fn(x) for x in x_list]
    x_attn = attn_fn(x_norm, wq, wk, wv, wo, n_head=n_head)
    x = [[ai + bi for ai, bi in zip(a, b)] for a, b in zip(x_attn, x_list)]
    x_norm2 = [norm_fn(xi) for xi in x]
    x_mlp = [mlp_fn(x_norm2[i], *mlp_w) for i in range(len(x_norm2))]
    x = [[ai + bi for ai, bi in zip(a, b)] for a, b in zip(x_mlp, x)]
    return x


COMPONENT_META = {
    "category": "composite",
    "category_label": "Kompozit Bloklar",
    "components": [
        {
            "id": "transformer_block",
            "label": "Transformer Block",
            "description": "Kompozit: Norm->Attn->+->Norm->MLP->+. Residual otomatik. n_layer ile tekrar. loop_count > 1 ile Looped Transformer: ayni katmanlar birden cok tur calisir. Cift tikla: tum ayarlar.",
            "inputs": 1,
            "outputs": 1,
            "params": [
                "norm_type", "attn_type", "mlp_type", "pos_type", "n_head", "n_kv_groups",
                "residual_type", "norm_pos", "qk_norm", "rope_alpha", "nope_interval", "sliding_window", "full_attn_interval",
                "mla_latent_dim", "n_experts", "n_active_experts", "n_shared_experts", "tie_embeddings",
                "loop_count", "loop_prelude", "loop_coda", "loop_inject", "loop_exit", "exit_threshold"
            ]
        },
        {
            "id": "encoder_block",
            "label": "Encoder Block (BERT)",
            "description": "BERT tarzi maskeli dil modeli: cift yonlu attention ile tum tokenlar birbirini gorur, model gizlenen (_) tokenlari tahmin eder.",
            "inputs": 1,
            "outputs": 1,
            "params": ["norm_type", "mlp_type", "n_head"]
        }
    ]
}
