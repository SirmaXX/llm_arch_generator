// Hazir mimariler. nodes: tuvaldeki node'lar, connections: [kaynak, hedef, giris no (varsayilan 1)],
// config: soldaki model ayarlari, blockConfig: Block node'unun ayarlari.
// Yapilar gercek modellerin config/kaynak kodundan alindi; katman, head ve uzman sayilari saf
// Python'da egitilebilsin diye kucultuldu.

// Tokenizer -> Embedding -> Block -> LM Head
function blockPreset(tokenizer, config, blockConfig, blockType) {
    return {
        nodes: [
            { type: tokenizer, x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: blockType || 'transformer_block', x: 300, y: 220 },
            { type: 'output', x: 300, y: 560 }
        ],
        connections: [[0, 1], [1, 2], [2, 3]],
        config, blockConfig
    };
}

const COMPONENT_PRESETS = {
    // Tek katman, tekil node'larla: her residual bir "Residual Add" node'u (gercek GPT-2'de embedding baglidir)
    "gpt2": {
        nodes: [
            { type: 'bpe_tokenizer', x: 60, y: 40 },
            { type: 'embedding', x: 60, y: 150 },
            { type: 'layernorm', x: 60, y: 260 },
            { type: 'attention', x: 60, y: 350 },
            { type: 'residual_add', x: 330, y: 200 },
            { type: 'layernorm', x: 330, y: 310 },
            { type: 'gelu', x: 330, y: 400 },
            { type: 'residual_add', x: 600, y: 260 },
            { type: 'layernorm', x: 600, y: 370 },
            { type: 'output', x: 600, y: 460 }
        ],
        connections: [[0, 1], [1, 2], [2, 3], [3, 4], [1, 4, 2], [4, 5], [5, 6], [6, 7], [4, 7, 2], [7, 8], [8, 9]],
        config: { n_layer: 1, n_head: 4 }
    },
    "modern_swiglu": blockPreset('bpe_tokenizer', { n_layer: 2, n_head: 4 },
        { norm_type: 'rmsnorm', attn_type: 'attention', mlp_type: 'swiglu', pos_type: 'none' }),
    "deep_linear": {
        nodes: [
            { type: 'char_tokenizer', x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: 'linear', x: 300, y: 210 },
            { type: 'relu', x: 300, y: 290 },
            { type: 'linear', x: 300, y: 370 },
            { type: 'output', x: 300, y: 450 }
        ],
        connections: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]],
        config: { n_layer: 1 }
    },
    // meta-llama/Meta-Llama-3-8B: GQA (32/8), RoPE, tiktoken
    "llama3_gqa": blockPreset('tiktoken_tokenizer', { n_layer: 4, n_head: 8, n_kv_groups: 2 },
        { norm_type: 'rmsnorm', attn_type: 'grouped_query_attention', mlp_type: 'swiglu', pos_type: 'rope' }),
    // mistralai/Mistral-7B-v0.3: GQA (32/8), RoPE, SentencePiece
    "mistral_gqa": blockPreset('sentencepiece_tokenizer', { n_layer: 4, n_head: 8, n_kv_groups: 2 },
        { norm_type: 'rmsnorm', attn_type: 'grouped_query_attention', mlp_type: 'swiglu', pos_type: 'rope' }),
    // PaLM: paralel residual, tek K/V head'i (MQA), SwiGLU, RoPE, bagli embedding
    "palm_parallel": blockPreset('sentencepiece_tokenizer', { n_layer: 2, n_head: 4 },
        { norm_type: 'layernorm', attn_type: 'multi_query_attention', mlp_type: 'swiglu', pos_type: 'rope', residual_type: 'parallel', tie_embeddings: 'on' }),
    // bigscience/bloom: ALiBi, GELU, LayerNorm, bagli embedding
    "bloom_alibi": blockPreset('bpe_tokenizer', { n_layer: 2, n_head: 4 },
        { norm_type: 'layernorm', attn_type: 'attention', mlp_type: 'gelu', pos_type: 'alibi', tie_embeddings: 'on' }),
    // T5'in parcalariyla yalnizca decoder: Unigram tokenizer, goreceli pozisyon bias'i, ReLU, RMSNorm
    "t5_unigram": blockPreset('unigram_tokenizer', { n_layer: 2, n_head: 4 },
        { norm_type: 'rmsnorm', attn_type: 'attention', mlp_type: 'relu', pos_type: 'relative_position_bias' }),
    // BERT tarzi maskeli dil modeli
    "bert_encoder": blockPreset('wordpiece_tokenizer',
        { n_layer: 2, n_head: 4, type_vocab_size: 2, hidden_dropout_prob: 0.1, attention_probs_dropout_prob: 0.1, initializer_range: 0.02, layer_norm_eps: 1e-12 },
        { norm_type: 'layernorm', mlp_type: 'gelu' }, 'encoder_block'),
    // tencent/HY-MT1.5-7B: GQA, RoPE'den SONRA QK-Norm, NTK-alpha RoPE (alpha=1000), bagli embedding
    "hy_mt15": blockPreset('bpe_tokenizer', { n_layer: 2, n_head: 4, n_kv_groups: 2 },
        { norm_type: 'rmsnorm', attn_type: 'grouped_query_attention', mlp_type: 'swiglu', pos_type: 'ntk_rope', rope_alpha: 1000, qk_norm: 'post_rope', tie_embeddings: 'on' }),
    // Qwen/Qwen3-8B: GQA, RoPE'den ONCE QK-Norm
    "qwen3": blockPreset('bpe_tokenizer', { n_layer: 2, n_head: 4, n_kv_groups: 2 },
        { norm_type: 'rmsnorm', attn_type: 'grouped_query_attention', mlp_type: 'swiglu', pos_type: 'rope', qk_norm: 'pre_rope' }),
    // openai/gpt-oss-20b: MoE (gercekte 32 uzman, 4 aktif), sirayla kayan pencere ve tam attention
    "gpt_oss": blockPreset('tiktoken_tokenizer', { n_layer: 2, n_head: 4, n_kv_groups: 2 },
        { norm_type: 'rmsnorm', attn_type: 'grouped_query_attention', mlp_type: 'moe', pos_type: 'rope', n_experts: 4, n_active_experts: 2, sliding_window: 4, full_attn_interval: 2 }),
    // HuggingFaceTB/SmolLM3-3B: GQA, her 4. katman RoPE'siz, bagli embedding
    "smollm3": blockPreset('bpe_tokenizer', { n_layer: 4, n_head: 4, n_kv_groups: 2 },
        { norm_type: 'rmsnorm', attn_type: 'grouped_query_attention', mlp_type: 'swiglu', pos_type: 'rope', nope_interval: 4, tie_embeddings: 'on' }),
    // DeepSeek-V3 ailesi: MLA ve paylasilan uzmanli MoE. V3.2'nin seyrek attention'i (DSA) yok
    "deepseek_v3": blockPreset('bpe_tokenizer', { n_layer: 2, n_head: 4 },
        { norm_type: 'rmsnorm', attn_type: 'multi_head_latent_attention', mlp_type: 'moe', pos_type: 'rope', mla_latent_dim: 8, n_experts: 4, n_active_experts: 2, n_shared_experts: 1 }),
    // ByteDance/Ouro-1.4B: tum katmanlar 4 tur, cift tarafli norm, ogrenilen cikis kapisi
    "ouro_looped": blockPreset('bpe_tokenizer', { n_layer: 2, n_head: 4 },
        { norm_type: 'rmsnorm', attn_type: 'attention', mlp_type: 'swiglu', pos_type: 'rope', norm_pos: 'sandwich', loop_count: 4, loop_exit: 'gate', exit_threshold: 1 }),
    // tomg-group-umd/huginn-0125: giris / dongu / cikis katmanlari, her turda girdi yeniden verilir (gercekte 2/4/2 katman, 32 tur)
    "huginn_looped": blockPreset('bpe_tokenizer', { n_layer: 3, n_head: 4 },
        { norm_type: 'rmsnorm', attn_type: 'attention', mlp_type: 'swiglu', pos_type: 'rope', norm_pos: 'sandwich_residual', tie_embeddings: 'on', loop_count: 4, loop_prelude: 1, loop_coda: 1, loop_inject: 'concat' })
};
