// Tuvaldeki node'lari tek bir model tanimina cevirir. Kod ureticileri, dogrulama ve
// istatistikler ayni tanimi okur; boylece ekranda gorunen ile uretilen kod ayrisamaz.

const MLP_TYPES = ['swiglu', 'relu', 'gelu', 'glu', 'geglu', 'moe'];
const NORM_TYPES = ['rmsnorm', 'layernorm'];
const POSITION_NODES = ['rope', 'ntk_rope', 'alibi', 'relative_position_bias'];
const BLOCK_NODES = ['transformer_block', 'encoder_block'];
const INPUT_NAMES = ['birinci', 'ikinci'];

function isTokenizerNode(node) { return TOKENIZER_SOURCES[node.name] !== undefined; }

function nodeLabel(node) {
    const comp = findComponentById(node.name);
    return comp ? comp.label : node.name;
}

// LM Head'e ulasan node'lar; her node kendi girislerinden sonra gelir. Digerleri modele girmez.
function traceConnectedChain(nodes) {
    const byId = {};
    nodes.forEach(n => { byId[n.id] = n; });
    const state = {}, chain = [];
    let cyclic = false;
    const visit = id => {
        if (state[id] === 'done' || !byId[id]) return;
        if (state[id] === 'open') { cyclic = true; return; }
        state[id] = 'open';
        const sources = {};  // giris no -> bagli node id'leri
        Object.entries(byId[id].inputs || {}).forEach(([name, input]) => {
            sources[Number(name.replace('input_', ''))] = (input.connections || []).map(c => Number(c.node));
        });
        Object.keys(sources).forEach(i => sources[i].forEach(visit));
        state[id] = 'done';
        chain.push(Object.assign({}, byId[id], { sources }));
    };
    nodes.filter(n => n.name === 'output').forEach(n => visit(n.id));
    return { chain, cyclic };
}

// Baglantilarin anlamli olup olmadigi: her giris dolu, tokenizer -> Embedding -> ... -> LM Head
function wiringErrors(chain) {
    const errors = [];
    const byId = {};
    chain.forEach(n => { byId[n.id] = n; });
    const count = (filter, label) => {
        const found = chain.filter(filter).length;
        if (found === 0) errors.push(`${label} eksik`);
        if (found > 1) errors.push(`Zincirde yalnizca bir ${label} olabilir (${found} tane bagli)`);
    };
    count(isTokenizerNode, 'Tokenizer');
    count(n => n.name === 'embedding', 'Embedding');
    count(n => n.name === 'output', 'LM Head');
    chain.filter(n => !findComponentById(n.name)).forEach(n => errors.push(`"${n.name}" node'u desteklenmiyor; silin veya degistirin`));
    chain.filter(n => !isTokenizerNode(n) && findComponentById(n.name)).forEach(node => {
        const label = nodeLabel(node);
        for (let i = 1; i <= findComponentById(node.name).inputs; i++) {
            const sources = node.sources[i] || [];
            if (sources.length === 0) errors.push(`${label}: ${INPUT_NAMES[i - 1]} girisi bagli degil`);
            if (sources.length > 1) errors.push(`${label}: ${INPUT_NAMES[i - 1]} girisine birden fazla baglanti var. Toplamak icin Residual Add kullanin`);
            const fromTokenizer = sources.some(id => isTokenizerNode(byId[id]));
            if (node.name === 'embedding' && sources.length > 0 && !fromTokenizer) errors.push('Embedding girisine bir Tokenizer baglanmali');
            if (node.name !== 'embedding' && fromTokenizer) errors.push(`${label}: Tokenizer yalnizca Embedding'e baglanabilir`);
        }
    });
    const blocks = chain.filter(n => BLOCK_NODES.includes(n.name));
    const singles = chain.filter(n => !isTokenizerNode(n) && !['embedding', 'output'].includes(n.name) && !BLOCK_NODES.includes(n.name) && findComponentById(n.name));
    if (blocks.length > 1) errors.push(`Zincirde yalnizca bir Block olabilir (${blocks.length} tane bagli). Katman sayisi icin n_layer'i artirin`);
    if (blocks.length > 0 && singles.length > 0) {
        errors.push(`${nodeLabel(blocks[0])} tek basina kullanilir: ${singles.map(nodeLabel).join(', ')} yerine Block'un kendi ayarlarini secin`);
    }
    if (chain.filter(n => POSITION_NODES.includes(n.name)).length > 1) errors.push('Zincirde yalnizca bir pozisyon node\'u olabilir');
    return errors;
}

function configErrors(cfg) {
    const errors = ['n_embd', 'block_size', 'n_layer', 'n_head', 'n_kv_groups', 'train_steps'].filter(k => !(cfg[k] >= 1)).map(k => `${k} en az 1 olmali`);
    if (!(cfg.learning_rate > 0)) errors.push("learning_rate 0'dan buyuk olmali");
    if (!(cfg.warmup_steps >= 0)) errors.push('warmup_steps negatif olamaz');
    return errors;
}

function encoderConfigErrors(cfg) {
    const errors = ['hidden_dropout_prob', 'attention_probs_dropout_prob'].filter(k => !(cfg[k] >= 0 && cfg[k] < 1)).map(k => `${k} 0 ile 1 arasinda olmali`);
    if (!(cfg.type_vocab_size >= 1)) errors.push('type_vocab_size en az 1 olmali');
    ['initializer_range', 'layer_norm_eps'].filter(k => !(cfg[k] > 0)).forEach(k => errors.push(`${k} 0'dan buyuk olmali`));
    return errors;
}

// { kind: 'decoder' | 'encoder' | 'chain', spec, body, tokenizer, cfg, errors, warnings, orphans }
//   body: Embedding ile LM Head arasindaki node'lar; agirligi olanlar kendi spec'ini tasir
function readCanvasModel() {
    const cfg = getModelConfig();
    const nodes = Object.values(editor.export().drawflow.Home.data);
    const model = { cfg, empty: nodes.length === 0, errors: [], warnings: [], orphans: [], body: [] };
    if (model.empty) { model.errors.push('Tuval bos'); return model; }
    const { chain, cyclic } = traceConnectedChain(nodes);
    if (chain.length === 0) { model.errors.push('LM Head (Cikis) node\'u eksik'); return model; }
    model.orphans = nodes.filter(n => !chain.some(c => c.id === n.id));
    if (model.orphans.length > 0) model.warnings.push(`${model.orphans.length} baglantisiz node koda dahil edilmez: ${model.orphans.map(nodeLabel).join(', ')}`);
    model.errors.push(...(cyclic ? ['Dairesel baglanti var: bir node kendi ciktisini girdi olarak aliyor'] : wiringErrors(chain)), ...configErrors(cfg));
    if (model.errors.length > 0) return model;

    const tokenizer = chain.find(isTokenizerNode);
    model.tokenizer = { name: tokenizer.name, params: {} };
    findComponentById(tokenizer.name).params.forEach(p => {
        const given = (tokenizer.data || {})[p];
        const value = Number(given === undefined ? defaultParam(tokenizer.name, p, cfg) : given);
        if (!Number.isInteger(value) || value < 0) model.errors.push(`${nodeLabel(tokenizer)}: ${p} negatif olmayan bir tam sayi olmali`);
        model.tokenizer.params[p] = value;
    });

    const block = chain.find(n => BLOCK_NODES.includes(n.name));
    if (block) {
        model.kind = block.name === 'encoder_block' ? 'encoder' : 'decoder';
        model.spec = buildArchSpec(Object.assign({}, model.kind === 'encoder' ? ENCODER_DEFAULTS : {}, block.data), cfg);
        model.errors.push(...validateArchSpec(model.spec), ...(model.kind === 'encoder' ? encoderConfigErrors(cfg) : []));
        return model;
    }
    model.kind = 'chain';
    const position = chain.find(n => POSITION_NODES.includes(n.name));
    const shared = position ? { pos_type: position.name, rope_alpha: (position.data || {}).rope_alpha } : {};
    model.body = chain.filter(n => !isTokenizerNode(n) && n.name !== 'embedding').map(n => {
        const spec = ATTN_FUNCTIONS[n.name] ? buildArchSpec(Object.assign({}, n.data, shared, { attn_type: n.name }), cfg)
            : MLP_TYPES.includes(n.name) ? buildArchSpec(Object.assign({}, n.data, { mlp_type: n.name, n_head: 1 }), cfg) : null;
        return { id: n.id, name: n.name, sources: n.sources, spec };
    });
    model.embeddingId = chain.find(n => n.name === 'embedding').id;
    const attention = model.body.filter(n => ATTN_FUNCTIONS[n.name]);
    model.spec = attention.length > 0 ? attention[0].spec : buildArchSpec(Object.assign({ n_head: 1 }, shared), cfg);
    model.errors.push(...new Set(model.body.filter(n => n.spec).flatMap(n => validateArchSpec(n.spec))));
    if (attention.some(n => n.spec.rope_base !== model.spec.rope_base)) model.errors.push('NTK RoPE: tum attention node\'larinda ayni n_head ve attention turu kullanilmali');
    if (attention.length === 0) {
        model.warnings.push('Attention yok - model baglam ogrenemez');
        if (position) model.warnings.push(`${nodeLabel(position)} attention olmadan etkisiz`);
    }
    if (cfg.n_layer > 1) model.warnings.push('n_layer yalnizca Transformer/Encoder Block\'u tekrarlar; tekil node\'lar bir kez calisir');
    return model;
}

function countCanvasModel(model, vocabSize) {
    const { spec, cfg } = model;
    if (model.kind !== 'chain') {
        const counts = countArchSpec(spec, vocabSize);
        if (model.kind === 'encoder') counts.params += cfg.type_vocab_size * spec.n_embd;
        return counts;
    }
    const head = vocabSize * spec.n_embd;
    let params = 2 * head + (spec.learned_pos ? spec.block_size * spec.n_embd : 0);
    if (spec.pos_type === 'relative_position_bias') params += chainMaxHeads(model) * REL_BIAS_BUCKETS;
    let multiplies = head;
    model.body.forEach(node => {
        const weights = countMatrices(chainNodeMatrices(node), node.spec || spec);
        params += weights;
        multiplies += MLP_TYPES.includes(node.name) ? mlpMultiplies(node.spec) : weights;
    });
    return { params, flops: 2 * multiplies };
}

function chainMaxHeads(model) { return Math.max(...model.body.filter(n => ATTN_FUNCTIONS[n.name]).map(n => n.spec.n_head), 1); }

function chainNodeMatrices(node) {
    if (node.name === 'linear') return [['linear_w', 'n_embd', 'n_embd']];
    if (ATTN_FUNCTIONS[node.name]) return attnMatrices(node.spec);
    return MLP_TYPES.includes(node.name) ? mlpMatrices(node.spec) : [];
}
