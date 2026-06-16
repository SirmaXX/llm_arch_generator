const COMPONENT_PRESETS = {
    "gpt2_relu": {
        nodes: [
            { type: 'char_tokenizer', x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: 'layernorm', x: 300, y: 210 },
            { type: 'attention', x: 300, y: 290 },
            { type: 'layernorm', x: 300, y: 370 },
            { type: 'relu', x: 300, y: 450 },
            { type: 'output', x: 300, y: 530 }
        ],
        connections: [[0,1],[1,2],[2,3],[3,4],[4,5],[5,6]],
        config: { n_layer: 1 }
    },
    "modern_swiglu": {
        nodes: [
            { type: 'bpe_tokenizer', x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: 'transformer_block', x: 300, y: 280 },
            { type: 'output', x: 300, y: 400 }
        ],
        connections: [[0,1],[1,2],[2,3]],
        config: { n_layer: 2 },
        blockConfig: { norm_type: 'rmsnorm', attn_type: 'attention', mlp_type: 'swiglu', pos_type: 'none' }
    },
    "deep_linear": {
        nodes: [
            { type: 'char_tokenizer', x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: 'linear', x: 300, y: 210 },
            { type: 'relu', x: 300, y: 290 },
            { type: 'linear', x: 300, y: 370 },
            { type: 'output', x: 300, y: 450 }
        ],
        connections: [[0,1],[1,2],[2,3],[3,4],[4,5]],
        config: { n_layer: 1 }
    },
    "llama3_gqa": {
        nodes: [
            { type: 'bpe_tokenizer', x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: 'transformer_block', x: 300, y: 280 },
            { type: 'output', x: 300, y: 400 }
        ],
        connections: [[0,1],[1,2],[2,3]],
        config: { n_layer: 4, n_head: 8 },
        blockConfig: { norm_type: 'rmsnorm', attn_type: 'grouped_query_attention', mlp_type: 'swiglu', pos_type: 'rope', n_kv_groups: 2 }
    },
    "bert_wordpiece": {
        nodes: [
            { type: 'wordpiece_tokenizer', x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: 'transformer_block', x: 300, y: 280 },
            { type: 'output', x: 300, y: 400 }
        ],
        connections: [[0,1],[1,2],[2,3]],
        config: { n_layer: 2 },
        blockConfig: { norm_type: 'layernorm', attn_type: 'attention', mlp_type: 'gelu', pos_type: 'none' }
    },
    "unigram_demo": {
        nodes: [
            { type: 'unigram_tokenizer', x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: 'transformer_block', x: 300, y: 280 },
            { type: 'output', x: 300, y: 400 }
        ],
        connections: [[0,1],[1,2],[2,3]],
        config: { n_layer: 1 },
        blockConfig: { norm_type: 'rmsnorm', attn_type: 'attention', mlp_type: 'swiglu', pos_type: 'none' }
    },
    "mistral_mqa": {
        nodes: [
            { type: 'sentencepiece_tokenizer', x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: 'transformer_block', x: 300, y: 280 },
            { type: 'output', x: 300, y: 400 }
        ],
        connections: [[0,1],[1,2],[2,3]],
        config: { n_layer: 4, n_head: 8 },
        blockConfig: { norm_type: 'rmsnorm', attn_type: 'multi_query_attention', mlp_type: 'swiglu', pos_type: 'rope', n_kv_groups: 1 }
    },
    "palmlike_parallel": {
        nodes: [
            { type: 'tiktoken_tokenizer', x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: 'transformer_block', x: 300, y: 280 },
            { type: 'output', x: 300, y: 400 }
        ],
        connections: [[0,1],[1,2],[2,3]],
        config: { n_layer: 2, n_head: 8 },
        blockConfig: { norm_type: 'rmsnorm', attn_type: 'attention', mlp_type: 'geglu', pos_type: 'relative_position_bias' }
    },
    "whisper_glu": {
        nodes: [
            { type: 'word_tokenizer', x: 300, y: 50 },
            { type: 'embedding', x: 300, y: 130 },
            { type: 'transformer_block', x: 300, y: 280 },
            { type: 'output', x: 300, y: 400 }
        ],
        connections: [[0,1],[1,2],[2,3]],
        config: { n_layer: 2 },
        blockConfig: { norm_type: 'layernorm', attn_type: 'attention', mlp_type: 'glu', pos_type: 'alibi' }
    }
};
