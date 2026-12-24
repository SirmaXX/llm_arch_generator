// Uretilen saf Python kodunun model kismi: agirliklar, norm, attention, MLP/MoE, katman ve forward.
// codegen.js bu fonksiyonlari cagirir; ayarlar canvas_model.js'in okudugu modelden gelir.

const ATTN_FUNCTIONS = {
    attention: 'multi_head_attention',
    grouped_query_attention: 'grouped_query_attention',
    multi_query_attention: 'multi_query_attention',
    multi_head_latent_attention: 'multi_head_latent_attention',
};

// Norm ve MLP fonksiyonlari; yalnizca kullanilanlar yazilir
function pyNormFunctions(kinds) {
    const code = [];
    if (kinds.has('rmsnorm')) code.push(
        "def rmsnorm(x):",
        "    scale = (dot(x, x) / len(x) + ln_eps) ** -0.5",
        "    return [xi * scale for xi in x]\n");
    if (kinds.has('layernorm')) code.push(
        "def layernorm(x):",
        "    mean = sum(x) / len(x)",
        "    x = [xi - mean for xi in x]",
        "    scale = (dot(x, x) / len(x) + ln_eps) ** -0.5",
        "    return [xi * scale for xi in x]\n");
    return code;
}

const PY_ACTIVATIONS = { swiglu: 'g * g.sigmoid()', glu: 'g.sigmoid()', geglu: 'gelu(g)', relu: 'g.relu()', gelu: 'gelu(g)' };

function pyMlpFunctions(kinds) {
    const code = [];
    if (kinds.has('gelu') || kinds.has('geglu')) code.push(
        "def gelu(x):  # tanh yaklasimi (GPT-2)",
        "    return x * 0.5 * (1 + (0.7978845608028654 * (x + 0.044715 * x**3)).tanh())\n");
    MLP_TYPES.filter(t => PY_ACTIVATIONS[t] && (kinds.has(t) || (t === 'swiglu' && kinds.has('moe')))).forEach(t => code.push(...(isGatedMlp(t) ? [
        `def ${t}_mlp(x, w_gate, w_up, w_down):`,
        `    return linear([${PY_ACTIVATIONS[t]} * u for g, u in zip(linear(x, w_gate), linear(x, w_up))], w_down)\n`,
    ] : [
        `def ${t}_mlp(x, w1, w2):`,
        `    return linear([${PY_ACTIVATIONS[t]} for g in linear(x, w1)], w2)\n`,
    ])));
    if (kinds.has('moe')) code.push(...pyMoeFunction());
    return code;
}

function pyAttentionHelpers(spec) {
    const code = [];
    code.push("def split_heads(v, size):");
    code.push("    return [v[i:i+size] for i in range(0, len(v), size)]\n");
    if (usesRope(spec.pos_type)) {
        const rotated = spec.attn_type === 'multi_head_latent_attention' ? spec.rope_dim : spec.head_dim;
        if (spec.pos_type === 'ntk_rope' && rotated > 2) code.push(`rope_base = ${ROPE_THETA}.0 * ${spec.rope_alpha} ** (${rotated} / ${rotated - 2})  # NTK-alpha: taban = theta * alpha^(d/(d-2))`);
        else code.push(`rope_base = ${ROPE_THETA}.0`);
        code.push("def apply_rope(v, pos):");
        code.push("    # Vektorun iki yarisini (a, b) ciftleri olarak konuma bagli aciyla dondurur");
        code.push("    half = len(v) // 2");
        code.push("    first, second = [], []");
        code.push("    for i in range(half):");
        code.push("        angle = pos * rope_base ** (-i / half)");
        code.push("        c, s = math.cos(angle), math.sin(angle)");
        code.push("        a, b = v[i], v[i + half]");
        code.push("        first.append(a * c - b * s)");
        code.push("        second.append(b * c + a * s)");
        code.push("    return first + second\n");
        if (spec.nope_interval > 0) {
            code.push(`nope_interval = ${spec.nope_interval}`);
            code.push("def uses_rope(li):");
            code.push("    return (li + 1) % nope_interval != 0  # her nope_interval. katman RoPE'siz (NoPE)\n");
        }
    } else if (spec.pos_type === 'alibi') {
        code.push("def pos_bias(h, dist, n_head):");
        code.push("    return -dist * 2 ** (-8.0 * (h + 1) / n_head)  # ALiBi: uzaklikla dogrusal ceza\n");
    } else if (spec.pos_type === 'relative_position_bias') {
        code.push("def pos_bias(h, dist, n_head):");
        code.push(`    return state_dict['rel_bias'][h][min(dist, ${REL_BIAS_BUCKETS - 1})]  # uzakliga gore ogrenilen bias\n`);
    }
    if (spec.sliding_window > 0) {
        code.push(`sliding_window = ${spec.sliding_window}`);
        code.push("def is_sliding(li):");
        code.push(spec.full_attn_interval > 0
            ? `    return (li + 1) % ${spec.full_attn_interval} != 0  # her ${spec.full_attn_interval}. katman tam attention\n`
            : "    return True\n");
    }
    return code;
}

// Tum attention turleri ayni iskeleti paylasir; ayarlar satir ekler/cikarir
function pyAttentionFunction(kind, spec) {
    const code = [];
    const mla = kind === 'multi_head_latent_attention';
    const gqa = kind === 'grouped_query_attention';
    const weights = attnMatrices(Object.assign({}, spec, { attn_type: kind })).map(([name]) => name.replace('attn_', ''));
    const rope = usesRope(spec.pos_type);
    const indent = rope && spec.nope_interval > 0 ? '    ' : '';
    const hasBias = spec.pos_type === 'alibi' || spec.pos_type === 'relative_position_bias';
    const qkNorm = () => {
        code.push("    q = [rmsnorm(head) for head in q]  # QK-Norm");
        code.push("    k = [rmsnorm(head) for head in k]");
    };
    code.push(`def ${ATTN_FUNCTIONS[kind]}(x, ${weights.join(', ')}, keys, values, slot, pos_id, li=0, n_head=${spec.n_head}${gqa ? ', n_kv_groups=' + spec.n_kv_groups : ''}):`);
    code.push("    head_dim = len(x) // n_head");
    code.push("    q = split_heads(linear(x, wq), head_dim)");
    if (mla) {
        code.push("    latent = rmsnorm(linear(x, wdkv))  # K ve V'nin ortak sikistirilmis hali");
        code.push("    k_rope = linear(x, wkr)            # tum head'lerin paylastigi RoPE anahtari");
        code.push("    nope_dim = head_dim - len(k_rope)");
        if (rope) {
            if (indent) code.push("    if uses_rope(li):");
            code.push(`${indent}    q = [head[:nope_dim] + apply_rope(head[nope_dim:], pos_id) for head in q]`);
            code.push(`${indent}    k_rope = apply_rope(k_rope, pos_id)`);
        }
        code.push("    keys[slot].append(k_rope)");
        code.push("    values[slot].append(latent)        # cache'e K ve V yerine yalnizca latent yazilir");
    } else {
        code.push("    k = split_heads(linear(x, wk), head_dim)");
        code.push("    v = split_heads(linear(x, wv), head_dim)");
        if (spec.qk_norm === 'pre_rope') qkNorm();
        if (rope) {
            if (indent) code.push("    if uses_rope(li):");
            code.push(`${indent}    q = [apply_rope(head, pos_id) for head in q]`);
            code.push(`${indent}    k = [apply_rope(head, pos_id) for head in k]`);
        }
        if (spec.qk_norm === 'post_rope') qkNorm();
        code.push("    keys[slot].append(k)");
        code.push("    values[slot].append(v)");
    }
    code.push(spec.sliding_window > 0
        ? "    first = max(0, len(keys[slot]) - sliding_window) if is_sliding(li) else 0"
        : "    first = 0");
    if (mla) {
        code.push("    k_all = [[head + kr for head in split_heads(linear(c, wuk), nope_dim)] for c, kr in zip(values[slot][first:], keys[slot][first:])]");
        code.push("    v_all = [split_heads(linear(c, wuv), head_dim) for c in values[slot][first:]]");
    } else {
        code.push("    k_all, v_all = keys[slot][first:], values[slot][first:]");
    }
    code.push("    x_attn = []");
    code.push("    for h in range(n_head):");
    let g = 'h';
    if (gqa) { code.push("        g = h // (n_head // n_kv_groups)  # bu head'in ait oldugu KV grubu"); g = 'g'; }
    if (kind === 'multi_query_attention') g = '0';
    code.push(`        attn_logits = [dot(q[h], kt[${g}]) / head_dim ** 0.5 for kt in k_all]`);
    if (hasBias) code.push("        attn_logits = [s + pos_bias(h, len(attn_logits) - 1 - t, n_head) for t, s in enumerate(attn_logits)]");
    code.push("        attn_weights = softmax(attn_logits)");
    code.push(`        x_attn.extend([dot(attn_weights, [vt[${g}][j] for vt in v_all]) for j in range(head_dim)])`);
    code.push("    return linear(x_attn, wo)\n");
    return code;
}

function pyMoeFunction() {
    return [
        "def moe_mlp(x, layer, n_active, n_shared):",
        "    # Router en yuksek puanli n_active uzmani secer; yalnizca onlar calisir",
        "    scores = linear(x, layer['router'])",
        "    chosen = sorted(range(len(scores)), key=lambda e: scores[e].data, reverse=True)[:n_active]",
        "    gates = softmax([scores[e] for e in chosen])",
        "    run = lambda name: swiglu_mlp(x, layer[name + '_wg'], layer[name + '_wu'], layer[name + '_wd'])",
        "    outputs = [run(f'expert{e}') for e in chosen]",
        "    out = [dot(gates, [o[j] for o in outputs]) for j in range(len(x))]",
        "    for e in range(n_shared): out = [a + b for a, b in zip(out, run(f'shared{e}'))]",
        "    return out\n",
    ];
}

function pyAttentionCall(kind, input, spec, slot, li) {
    const weights = attnMatrices(Object.assign({}, spec, { attn_type: kind })).map(([name]) => `layer['${name}']`);
    const kv = kind === 'grouped_query_attention' ? `, n_kv_groups=${spec.n_kv_groups}` : '';
    return `${ATTN_FUNCTIONS[kind]}(${input}, ${weights.join(', ')}, keys, values, ${slot}, pos_id, ${li}, n_head=${spec.n_head}${kv})`;
}

function pyMlpCall(kind, input, spec) {
    if (kind === 'moe') return `moe_mlp(${input}, layer, n_active=${spec.n_active_experts}, n_shared=${spec.n_shared_experts})`;
    if (isGatedMlp(kind)) return `${kind}_mlp(${input}, layer['mlp_wg'], layer['mlp_wu'], layer['mlp_wd'])`;
    return `${kind}_mlp(${input}, layer['mlp_w1'], layer['mlp_w2'])`;
}

// Tek katman: norm yerlesimi norm_pos ayarina gore degisir
function pyTransformerLayer(spec) {
    const calls = input => [pyAttentionCall(spec.attn_type, input, spec, 'slot', 'li'), pyMlpCall(spec.mlp_type, input, spec)];
    const norm = `    x = ${spec.norm_type}(x)`;
    const code = ["def transformer_layer(x, li, slot, pos_id):", "    layer = state_dict['layers'][li]"];
    if (spec.residual_type === 'parallel') {
        const [attn, mlp] = calls('h');
        code.push(`    h = ${spec.norm_type}(x)  # paralel residual: attention ve MLP ayni norm'dan beslenir`);
        code.push(`    attn_out = ${attn}`, `    mlp_out = ${mlp}`);
        code.push("    return [a + b + c for a, b, c in zip(x, attn_out, mlp_out)]\n");
        return code;
    }
    calls('x').forEach(call => {
        code.push("    x_res = x");
        if (spec.norm_pos !== 'post') code.push(norm);
        code.push(`    x = ${call}`);
        if (spec.norm_pos === 'post' || spec.norm_pos === 'sandwich') code.push(norm + "  # alt katman cikisinda norm");
        code.push("    x = [a + b for a, b in zip(x, x_res)]");
        if (spec.norm_pos === 'sandwich_residual') code.push(norm + "  # residual toplamindan sonra norm");
    });
    code.push("    return x\n");
    return code;
}

function pyForward(spec) {
    const code = [];
    const embed = spec.learned_pos
        ? "    x = [t + p for t, p in zip(state_dict['wte'][token_id], state_dict['wpe'][pos_id])]"
        : "    x = state_dict['wte'][token_id]";
    const finalNorm = `    x = ${spec.norm_type}(x)`;
    if (!spec.looped) {
        code.push("def forward(token_id, pos_id):", embed);
        code.push("    for li in range(n_layer): x = transformer_layer(x, li, li, pos_id)");
        code.push(finalNorm, "    return linear(x, state_dict['lm_head'])\n");
        return code;
    }
    const inject = spec.loop_inject !== 'none';
    code.push(spec.gated ? "def forward_exits(token_id, pos_id):" : "def forward(token_id, pos_id):");
    code.push("    # Looped Transformer: dongu katmanlari ayni agirliklarla loop_count tur calisir.");
    code.push("    # KV cache her (tur, katman) cifti icin ayridir (slot).");
    code.push(embed, "    slot = 0");
    if (spec.loop_prelude > 0) {
        code.push("    for li in range(loop_prelude):");
        code.push("        x = transformer_layer(x, li, slot, pos_id); slot += 1");
    }
    if (inject) code.push("    x_in = x  # her turda yeniden verilen girdi");
    if (spec.loop_inject === 'concat') code.push("    x = [Value(0.0)] * n_embd  # dongu durumu sifirdan baslar");
    if (spec.gated) code.push("    logits_list, exit_probs, remaining = [], [], 1.0");
    code.push("    for r in range(loop_count):");
    if (spec.loop_inject === 'add') code.push("        if r > 0: x = [a + b for a, b in zip(x, x_in)]");
    if (spec.loop_inject === 'concat') code.push("        x = linear(x + x_in, state_dict['loop_adapter'])");
    code.push("        for li in range(loop_prelude, n_layer - loop_coda):");
    code.push("            x = transformer_layer(x, li, slot, pos_id); slot += 1");
    if (spec.gated) {
        code.push(`        x = ${spec.norm_type}(x)`);
        code.push("        logits_list.append(linear(x, state_dict['lm_head']))");
        code.push("        # Cikis kapisi: bu turda durma olasiligi; son tur kalan olasiligin tamamini alir");
        code.push("        stop = (linear(x, state_dict['exit_gate'])[0] + state_dict['exit_bias'][0][0]).sigmoid()");
        code.push("        exit_probs.append(remaining * stop if r < loop_count - 1 else remaining)");
        code.push("        remaining = remaining * (1 - stop)");
        code.push("    return logits_list, exit_probs\n");
        code.push("def forward(token_id, pos_id):");
        code.push("    # Birikimli cikis olasiligi esigi gecen ilk tur secilir. Sonraki tokenlarin cache'i eksik");
        code.push("    # kalmasin diye tum turlar yine de hesaplanir (Ouro'nun yayinlanan kodu da boyle calisir).");
        code.push("    logits_list, exit_probs = forward_exits(token_id, pos_id)");
        code.push("    total = 0.0");
        code.push("    for logits, p in zip(logits_list, exit_probs):");
        code.push("        total += p.data");
        code.push("        if total >= exit_threshold: return logits");
        code.push("    return logits_list[-1]\n");
        return code;
    }
    if (spec.loop_coda > 0) {
        code.push(finalNorm);
        code.push("    for li in range(n_layer - loop_coda, n_layer):");
        code.push("        x = transformer_layer(x, li, slot, pos_id); slot += 1");
    }
    code.push(finalNorm, "    return linear(x, state_dict['lm_head'])\n");
    return code;
}

// Encoder: tum tokenlar bir arada islenir, maske ve KV cache yoktur
function pyEncoderForward(spec, cfg) {
    const mlp = pyMlpCall(spec.mlp_type, 'h', spec);
    return [
        `hidden_dropout, attn_dropout = ${cfg.hidden_dropout_prob}, ${cfg.attention_probs_dropout_prob}`,
        "training = True  # dropout yalnizca egitimde acik",
        "def dropout(x, rate):",
        "    if not training or rate == 0: return x",
        "    return [xi * (1 / (1 - rate) if random.random() >= rate else 0.0) for xi in x]\n",
        "def bidirectional_attention(xs, wq, wk, wv, wo):",
        "    q, k, v = ([split_heads(linear(x, w), head_dim) for x in xs] for w in (wq, wk, wv))",
        "    out = []",
        "    for t in range(len(xs)):",
        "        x_attn = []",
        "        for h in range(n_head):",
        "            attn_weights = softmax([dot(q[t][h], ks[h]) / head_dim ** 0.5 for ks in k])",
        "            attn_weights = dropout(attn_weights, attn_dropout)",
        "            x_attn.extend([dot(attn_weights, [vs[h][j] for vs in v]) for j in range(head_dim)])",
        "        out.append(linear(x_attn, wo))",
        "    return out\n",
        "def forward(tokens, token_types=None):",
        "    # Tum dizinin logit'lerini bir kerede dondurur. token_types: cumle numaralari (varsayilan 0)",
        "    embeddings = zip(tokens, token_types or [0] * len(tokens), state_dict['wpe'])",
        "    xs = [[a + b + c for a, b, c in zip(state_dict['wte'][t], p, state_dict['wte_type'][s])] for t, s, p in embeddings]",
        "    for layer in state_dict['layers']:",
        `        hs = bidirectional_attention([${spec.norm_type}(x) for x in xs], layer['attn_wq'], layer['attn_wk'], layer['attn_wv'], layer['attn_wo'])`,
        "        xs = [[a + b for a, b in zip(x, dropout(h, hidden_dropout))] for x, h in zip(xs, hs)]",
        `        hs = [${spec.norm_type}(x) for x in xs]`,
        `        hs = [${mlp} for h in hs]`,
        "        xs = [[a + b for a, b in zip(x, dropout(h, hidden_dropout))] for x, h in zip(xs, hs)]",
        `    return [linear(${spec.norm_type}(x), state_dict['lm_head']) for x in xs]\n`,
    ];
}

// Tekil node'lar: her node girdisini tuvalde bagli oldugu node'dan alir
function pyChainForward(model) {
    const code = ["def forward(token_id, pos_id):"];
    code.push(model.spec.learned_pos
        ? "    x0 = [t + p for t, p in zip(state_dict['wte'][token_id], state_dict['wpe'][pos_id])]"
        : "    x0 = state_dict['wte'][token_id]");
    const vars = { [model.embeddingId]: 'x0' };
    let slot = 0, layer = 0, n = 0;
    model.body.forEach(node => {
        const input = i => vars[node.sources[i][0]];
        if (node.name === 'output') { code.push(`    return linear(${input(1)}, state_dict['lm_head'])\n`); return; }
        if (POSITION_NODES.includes(node.name)) { vars[node.id] = input(1); return; }  // attention icinde uygulanir
        if (chainNodeMatrices(node).length > 0) code.push(`    layer = state_dict['layers'][${layer++}]`);
        const expr = NORM_TYPES.includes(node.name) ? `${node.name}(${input(1)})`
            : ATTN_FUNCTIONS[node.name] ? pyAttentionCall(node.name, input(1), node.spec, slot++, 0)
            : MLP_TYPES.includes(node.name) ? pyMlpCall(node.name, input(1), node.spec)
            : node.name === 'linear' ? `linear(${input(1)}, layer['linear_w'])`
            : `[a + b for a, b in zip(${input(1)}, ${input(2)})]`;
        vars[node.id] = `x${++n}`;
        code.push(`    x${n} = ${expr}${node.name === 'residual_add' ? '  # residual' : ''}`);
    });
    return code;
}

function pyChainParameters(model) {
    const code = ["state_dict = {", "    'wte': matrix(vocab_size, n_embd),"];
    if (model.spec.learned_pos) code.push("    'wpe': matrix(block_size, n_embd),");
    if (model.spec.pos_type === 'relative_position_bias') code.push(`    'rel_bias': matrix(${chainMaxHeads(model)}, ${REL_BIAS_BUCKETS}),`);
    code.push("    'lm_head': matrix(vocab_size, n_embd)", "}");
    code.push("params = [p for mat in state_dict.values() for row in mat for p in row]");
    code.push("state_dict['layers'] = [  # agirligi olan her node icin bir sozluk");
    model.body.forEach(node => {
        const entries = chainNodeMatrices(node).map(([name, rows, cols]) => `'${name}': matrix(${evalDim(rows, node.spec || model.spec)}, ${evalDim(cols, node.spec || model.spec)})`);
        if (entries.length > 0) code.push(`    {${entries.join(', ')}},  # ${node.name}`);
    });
    code.push("]");
    code.push("for layer in state_dict['layers']:");
    code.push("    params.extend(p for mat in layer.values() for row in mat for p in row)");
    return code;
}

// make_layer, state_dict ve params (Block yolu)
function pyModelParameters(spec, typeVocab) {
    const code = [];
    const matrixLine = ([name, rows, cols, note]) => `    layer['${name}'] = matrix(${rows}, ${cols})${note ? '  # ' + note : ''}`;
    code.push(`n_head = ${spec.n_head}`, `n_kv_groups = ${spec.n_kv_groups}`, "head_dim = n_embd // n_head");
    if (spec.attn_type === 'multi_head_latent_attention') code.push(`latent_dim, rope_dim, nope_dim = ${spec.latent_dim}, ${spec.rope_dim}, ${spec.nope_dim}`);
    if (spec.mlp_type === 'moe') code.push(`n_experts, expert_dim = ${spec.n_experts}, ${spec.expert_dim}`);
    if (spec.looped) code.push(`loop_count, loop_prelude, loop_coda = ${spec.loop_count}, ${spec.loop_prelude}, ${spec.loop_coda}`);
    if (spec.gated) code.push(`exit_threshold = ${spec.exit_threshold}`, "exit_beta = 0.05  # cikis dagiliminin tek tura cokmesini onleyen entropi agirligi");
    code.push("def make_layer():", "    layer = {}");
    attnMatrices(spec).concat(mlpMatrices(spec)).forEach(m => code.push(matrixLine(m)));
    code.push("    return layer\n");
    const trained = ['wte'];
    code.push("state_dict = {", "    'wte': matrix(vocab_size, n_embd),");
    const add = (name, dims) => { code.push(`    '${name}': matrix(${dims}),`); trained.push(name); };
    if (spec.learned_pos) add('wpe', 'block_size, n_embd');
    if (spec.pos_type === 'relative_position_bias') add('rel_bias', `n_head, ${REL_BIAS_BUCKETS}`);
    if (spec.looped && spec.loop_inject === 'concat') add('loop_adapter', 'n_embd, 2 * n_embd');
    if (spec.gated) { add('exit_gate', '1, n_embd'); add('exit_bias', '1, 1'); }
    if (typeVocab) add('wte_type', `${typeVocab}, n_embd`);
    code.push("    'layers': [make_layer() for _ in range(n_layer)],");
    if (spec.tie_embeddings !== 'on') add('lm_head', 'vocab_size, n_embd');
    code.push("}");
    code.push(`params = [p for name in [${trained.map(n => `'${n}'`).join(', ')}] for row in state_dict[name] for p in row]`);
    code.push("for layer in state_dict['layers']:");
    code.push("    params.extend(p for mat in layer.values() for row in mat for p in row)");
    if (spec.tie_embeddings === 'on') code.push("state_dict['lm_head'] = state_dict['wte']  # bagli embedding: ayni matris, params'ta bir kez");
    return code;
}
