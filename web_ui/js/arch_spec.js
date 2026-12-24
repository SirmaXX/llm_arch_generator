// Transformer Block ayarlarinin tek kaynagi: varsayilanlar, dogrulama, agirlik
// boyutlari ve parametre sayimi. app.js (arayuz) ve codegen.js (uretici) bunu kullanir.

const BLOCK_PARAM_DEFAULTS = {
    norm_type: 'rmsnorm', attn_type: 'attention', mlp_type: 'swiglu', pos_type: 'none', n_head: 4, n_kv_groups: 2,
    residual_type: 'sequential', norm_pos: 'pre', qk_norm: 'none', rope_alpha: 1000, nope_interval: 0, sliding_window: 0, full_attn_interval: 0,
    mla_latent_dim: 8, n_experts: 4, n_active_experts: 2, n_shared_experts: 0, tie_embeddings: 'off',
    loop_count: 1, loop_prelude: 0, loop_coda: 0, loop_inject: 'none', loop_exit: 'none', exit_threshold: 1,
};

// Node parametresinin varsayilani: node turune ozel deger, config alani, genel varsayilan
const TOKENIZER_PARAM_DEFAULTS = { merge_count: 100, vocab_size: 200 };
const ENCODER_DEFAULTS = { norm_type: 'layernorm', mlp_type: 'gelu' };
function defaultParam(type, param, cfg) {
    if (type === 'encoder_block' && ENCODER_DEFAULTS[param]) return ENCODER_DEFAULTS[param];
    if (param === 'n_head' || param === 'n_kv_groups') return cfg[param];
    return TOKENIZER_PARAM_DEFAULTS[param] !== undefined ? TOKENIZER_PARAM_DEFAULTS[param] : BLOCK_PARAM_DEFAULTS[param];
}

const PARAM_HINTS = {
    merge_count: 'Ogrenilecek birlestirme sayisi. Buyudukce tokenlar uzar, sozluk buyur.',
    vocab_size: 'Hedef sozluk boyutu.',
    residual_type: "parallel: attention ve MLP ayni norm'dan beslenir, ikisi birden toplanir (PaLM).",
    norm_pos: 'pre: Llama/Qwen. post: alt katman cikisinda. sandwich: iki tarafta (Ouro). sandwich_residual: toplamdan sonra (Huginn).',
    qk_norm: 'Q ve K icin RMSNorm. pre_rope: Qwen3. post_rope: Hunyuan / HY-MT.',
    rope_alpha: 'NTK-alpha: RoPE tabanini uzun baglam icin buyutur (HY-MT: 1000).',
    nope_interval: 'Her N. katmanda RoPE uygulanmaz (SmolLM3: 4). 0 = kapali.',
    sliding_window: 'Her token yalnizca son N tokeni gorur. 0 = tam attention.',
    full_attn_interval: 'Kayan pencerede her N. katman tam attention olur (gpt-oss: 2). 0 = hicbiri.',
    mla_latent_dim: "KV cache'te saklanan sikistirilmis vektorun boyutu.",
    n_experts: 'Toplam uzman (kucuk SwiGLU) sayisi.',
    n_active_experts: 'Her token icin secilen uzman sayisi.',
    n_shared_experts: 'Her token icin her zaman calisan uzman sayisi (DeepSeek: 1).',
    tie_embeddings: 'LM Head, token embedding matrisini paylasir.',
    loop_count: 'Dongudeki katmanlar ayni agirliklarla kac tur calissin. 1 = dongu yok.',
    loop_prelude: 'Donguden once bir kez calisan katman sayisi.',
    loop_coda: 'Donguden sonra bir kez calisan katman sayisi.',
    loop_inject: 'Her turda girdiyi yeniden ver. add: toplama. concat: ogrenilen projeksiyon (Huginn).',
    loop_exit: 'gate: her turun cikis olasiligini ogrenir (Ouro).',
    exit_threshold: 'Birikimli cikis olasiligi bu esigi gecen ilk tur kullanilir. 1 = son tur.',
};

const REL_BIAS_BUCKETS = 32;
const ROPE_THETA = 10000;

// Baska bir secime bagli ayarlar: kosul saglanmiyorsa arayuzde gizlenir ve uretimde kullanilmaz
function isParamVisible(param, data) {
    const v = p => (data[p] !== undefined ? data[p] : BLOCK_PARAM_DEFAULTS[p]);
    const looped = v('loop_count') > 1;
    switch (param) {
        case 'n_kv_groups': return v('attn_type') === 'grouped_query_attention';
        case 'norm_pos': return v('residual_type') !== 'parallel';
        case 'qk_norm': return v('attn_type') !== 'multi_head_latent_attention';
        case 'mla_latent_dim': return v('attn_type') === 'multi_head_latent_attention';
        case 'rope_alpha': return v('pos_type') === 'ntk_rope';
        case 'nope_interval': return usesRope(v('pos_type'));
        case 'full_attn_interval': return v('sliding_window') > 0;
        case 'n_experts': case 'n_active_experts': case 'n_shared_experts': return v('mlp_type') === 'moe';
        case 'loop_prelude': case 'loop_coda': case 'loop_inject': case 'loop_exit': return looped;
        case 'exit_threshold': return looped && v('loop_exit') === 'gate';
        default: return true;
    }
}

function usesRope(posType) { return posType === 'rope' || posType === 'ntk_rope'; }

// Block node'unun (veya tekil node zincirinin) ayarlarini tam ve temiz bir tanima cevirir
function buildArchSpec(data, cfg) {
    const spec = { n_embd: cfg.n_embd, n_layer: cfg.n_layer || 1, block_size: cfg.block_size };
    const given = Object.assign({ n_head: cfg.n_head, n_kv_groups: cfg.n_kv_groups }, data);
    Object.keys(BLOCK_PARAM_DEFAULTS).forEach(p => {
        const fallback = BLOCK_PARAM_DEFAULTS[p];
        const value = given[p] === undefined || given[p] === '' ? fallback : given[p];
        spec[p] = typeof fallback === 'number' ? Number(value) : value;
    });
    // Gizli ayarlar etkisizdir; kullanicinin gormedigi bir deger ciktiyi degistirmemeli
    Object.keys(BLOCK_PARAM_DEFAULTS).forEach(p => { if (!isParamVisible(p, spec)) spec[p] = BLOCK_PARAM_DEFAULTS[p]; });
    if (spec.attn_type === 'attention') spec.n_kv_groups = spec.n_head;
    if (spec.attn_type === 'multi_query_attention') spec.n_kv_groups = 1;
    spec.head_dim = Math.floor(spec.n_embd / spec.n_head);
    // MLA: her head'in bir kismi RoPE'li (paylasilan anahtar), kalani latent'ten gelir
    spec.rope_dim = 2 * Math.floor(spec.head_dim / 4);
    spec.nope_dim = spec.head_dim - spec.rope_dim;
    spec.latent_dim = spec.mla_latent_dim;
    spec.expert_dim = Math.max(1, Math.floor(4 * spec.n_embd / spec.n_active_experts));
    spec.looped = spec.loop_count > 1;
    spec.gated = spec.looped && spec.loop_exit === 'gate';
    spec.learned_pos = !usesRope(spec.pos_type) && spec.pos_type !== 'alibi' && spec.pos_type !== 'relative_position_bias';
    const rotated = spec.attn_type === 'multi_head_latent_attention' ? spec.rope_dim : spec.head_dim;
    spec.rope_base = spec.pos_type === 'ntk_rope' && rotated > 2
        ? ROPE_THETA * Math.pow(spec.rope_alpha, rotated / (rotated - 2)) : ROPE_THETA;
    return spec;
}

function validateArchSpec(spec) {
    const errors = [];
    const isInt = (v, min) => Number.isInteger(v) && v >= min;
    Object.keys(BLOCK_PARAM_DEFAULTS).filter(p => CYCLE_PARAMS[p] && !CYCLE_PARAMS[p].includes(spec[p])).forEach(p => {
        errors.push(`${p}: "${spec[p]}" desteklenmiyor. Secenekler: ${CYCLE_PARAMS[p].join(', ')}`);
    });
    if (errors.length > 0) return errors;
    if (!isInt(spec.n_head, 1) || spec.n_embd % spec.n_head !== 0) {
        errors.push(`n_embd (${spec.n_embd}) n_head (${spec.n_head}) ile bolunmuyor`);
        return errors;
    }
    if (spec.attn_type === 'grouped_query_attention' && (!isInt(spec.n_kv_groups, 1) || spec.n_head % spec.n_kv_groups !== 0)) {
        errors.push(`GQA: n_head (${spec.n_head}) n_kv_groups (${spec.n_kv_groups}) ile bolunmuyor`);
    }
    if (usesRope(spec.pos_type) && spec.attn_type !== 'multi_head_latent_attention' && spec.head_dim % 2 !== 0) {
        errors.push(`RoPE: head boyutu (n_embd / n_head = ${spec.head_dim}) cift olmali`);
    }
    if (spec.pos_type === 'ntk_rope' && !(spec.rope_alpha > 0)) errors.push('NTK RoPE: rope_alpha 0\'dan buyuk olmali');
    [['nope_interval', 0], ['sliding_window', 0], ['full_attn_interval', 0], ['mla_latent_dim', 1], ['n_shared_experts', 0],
     ['loop_count', 1], ['loop_prelude', 0], ['loop_coda', 0]].forEach(([p, min]) => {
        if (!isInt(spec[p], min)) errors.push(`${p} en az ${min} olan bir tam sayi olmali`);
    });
    if (spec.mlp_type === 'moe' && (!isInt(spec.n_experts, 1) || !isInt(spec.n_active_experts, 1) || spec.n_active_experts > spec.n_experts)) {
        errors.push(`MoE: aktif uzman (${spec.n_active_experts}) 1 ile toplam uzman (${spec.n_experts}) arasinda olmali`);
    }
    if (spec.looped && spec.loop_prelude + spec.loop_coda >= spec.n_layer) {
        errors.push(`Dongu: loop katman kalmadi; loop_prelude + loop_coda (${spec.loop_prelude + spec.loop_coda}) n_layer'dan (${spec.n_layer}) kucuk olmali`);
    }
    if (spec.gated && spec.loop_coda > 0) errors.push('Dongu: cikis kapisi (gate) icin loop_coda 0 olmali');
    return errors;
}

// [ad, satir, sutun, aciklama]: boyutlar uretilen Python'da da ayni ifadeyle yazilir
function attnMatrices(spec) {
    if (spec.attn_type === 'multi_head_latent_attention') return [
        ['attn_wq', 'n_embd', 'n_embd'],
        ['attn_wdkv', 'latent_dim', 'n_embd', 'MLA: girdiyi latent\'e sikistirir'],
        ['attn_wkr', 'rope_dim', 'n_embd', 'MLA: head\'lerin paylastigi RoPE anahtari'],
        ['attn_wuk', 'n_head * nope_dim', 'latent_dim', 'MLA: latent -> K'],
        ['attn_wuv', 'n_embd', 'latent_dim', 'MLA: latent -> V'],
        ['attn_wo', 'n_embd', 'n_embd'],
    ];
    const kv = { grouped_query_attention: ['n_kv_groups * head_dim', 'GQA: kucuk'], multi_query_attention: ['head_dim', 'MQA: tek head,'] }[spec.attn_type] || ['n_embd'];
    return [
        ['attn_wq', 'n_embd', 'n_embd'],
        ['attn_wk', kv[0], 'n_embd', kv[1] && kv[1] + ' K'],
        ['attn_wv', kv[0], 'n_embd', kv[1] && kv[1] + ' V'],
        ['attn_wo', 'n_embd', 'n_embd'],
    ];
}

function mlpMatrices(spec) {
    if (spec.mlp_type === 'moe') {
        const mats = [['router', 'n_experts', 'n_embd', 'MoE: uzman secici']];
        const expert = name => mats.push([name + '_wg', 'expert_dim', 'n_embd'], [name + '_wu', 'expert_dim', 'n_embd'], [name + '_wd', 'n_embd', 'expert_dim']);
        for (let e = 0; e < spec.n_experts; e++) expert('expert' + e);
        for (let e = 0; e < spec.n_shared_experts; e++) expert('shared' + e);
        return mats;
    }
    if (isGatedMlp(spec.mlp_type)) return [['mlp_wg', '4 * n_embd', 'n_embd'], ['mlp_wu', '4 * n_embd', 'n_embd'], ['mlp_wd', 'n_embd', '4 * n_embd']];
    return [['mlp_w1', '4 * n_embd', 'n_embd'], ['mlp_w2', 'n_embd', '4 * n_embd']];
}

function isGatedMlp(mlpType) { return mlpType === 'swiglu' || mlpType === 'glu' || mlpType === 'geglu'; }

// 'n_kv_groups * head_dim' gibi carpim ifadelerini sayiya cevirir
function evalDim(expr, spec) {
    return expr.split(' * ').reduce((acc, t) => acc * (isNaN(t) ? spec[t] : Number(t)), 1);
}

function countMatrices(mats, spec) {
    return mats.reduce((sum, [, rows, cols]) => sum + evalDim(rows, spec) * evalDim(cols, spec), 0);
}

// Bir token icin calisan MLP carpma sayisi (MoE'de yalnizca secilen uzmanlar)
function mlpMultiplies(spec) {
    const idle = spec.mlp_type === 'moe' ? (spec.n_experts - spec.n_active_experts) * 3 * spec.expert_dim * spec.n_embd : 0;
    return countMatrices(mlpMatrices(spec), spec) - idle;
}

// Toplam parametre ve token basina FLOPs. Dongu parametre eklemez, yalnizca islemi artirir.
function countArchSpec(spec, vocabSize) {
    const attn = countMatrices(attnMatrices(spec), spec);
    const mlp = countMatrices(mlpMatrices(spec), spec);
    const head = vocabSize * spec.n_embd;
    let params = head + (spec.tie_embeddings === 'on' ? 0 : head) + spec.n_layer * (attn + mlp);
    if (spec.learned_pos) params += spec.block_size * spec.n_embd;
    if (spec.pos_type === 'relative_position_bias') params += spec.n_head * REL_BIAS_BUCKETS;
    const core = spec.n_layer - spec.loop_prelude - spec.loop_coda;
    const applications = spec.looped ? spec.loop_prelude + core * spec.loop_count + spec.loop_coda : spec.n_layer;
    let multiplies = head + applications * (attn + mlpMultiplies(spec));
    if (spec.looped && spec.loop_inject === 'concat') {
        params += 2 * spec.n_embd * spec.n_embd;
        multiplies += spec.loop_count * 2 * spec.n_embd * spec.n_embd;
    }
    if (spec.gated) {
        params += spec.n_embd + 1;
        multiplies += spec.loop_count * (spec.n_embd + 1) + (spec.loop_count - 1) * head;
    }
    return { params, flops: 2 * multiplies, applications };
}
