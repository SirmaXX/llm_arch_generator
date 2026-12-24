// PyTorch uretici: tokenizer, model, egitim ve metin uretme iceren tek basina calisan script.
// Saf Python ciktisiyla ayni modeli tanimlar (tests/test_pytorch_parity.py ayni agirliklarla karsilastirir).

function ptNormClass(normType) { return normType === 'rmsnorm' ? 'RMSNorm' : 'nn.LayerNorm'; }

function ptHelpers(spec, needsRmsNorm) {
    const code = [];
    if (needsRmsNorm) {
        code.push("class RMSNorm(nn.Module):");
        code.push("    def __init__(self, dim, eps=ln_eps):");
        code.push("        super().__init__()");
        code.push("        self.eps = eps");
        code.push("        self.weight = nn.Parameter(torch.ones(dim))");
        code.push("    def forward(self, x):");
        code.push("        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight\n");
    }
    if (usesRope(spec.pos_type)) {
        code.push(`rope_base = ${spec.rope_base}${Number.isInteger(spec.rope_base) ? '.0' : ''}${spec.pos_type === 'ntk_rope' ? `  # NTK-alpha (alpha=${spec.rope_alpha})` : ''}`);
        code.push("def apply_rope(x):  # x: (..., T, d)");
        code.push("    T, half = x.shape[-2], x.shape[-1] // 2");
        code.push("    inv_freq = rope_base ** (-torch.arange(half, device=x.device) / half)");
        code.push("    angle = torch.arange(T, device=x.device)[:, None] * inv_freq");
        code.push("    a, b = x[..., :half], x[..., half:]");
        code.push("    return torch.cat([a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()], dim=-1)\n");
    }
    return code;
}

function ptAttention(spec, className, dropout) {
    const code = [];
    const rope = usesRope(spec.pos_type);
    const mla = spec.attn_type === 'multi_head_latent_attention';
    const qk = spec.qk_norm !== 'none';
    const linear = (name, from, to) => code.push(`        self.${name} = nn.Linear(${from}, ${to}, bias=False)`);
    code.push(`class ${className || 'Attention'}(nn.Module):`);
    code.push(`    def __init__(self, n_embd, n_head${rope ? ', use_rope' : ''}):`);
    code.push("        super().__init__()");
    code.push("        self.n_head, self.head_dim = n_head, n_embd // n_head");
    if (rope) code.push("        self.use_rope = use_rope");
    linear('wq', 'n_embd', 'n_embd');
    if (mla) {
        code.push(`        self.nope_dim, rope_dim, latent_dim = ${spec.nope_dim}, ${spec.rope_dim}, ${spec.latent_dim}`);
        linear('wdkv', 'n_embd', 'latent_dim');
        linear('wkr', 'n_embd', 'rope_dim');
        linear('wuk', 'latent_dim', 'n_head * self.nope_dim');
        linear('wuv', 'latent_dim', 'n_embd');
        code.push("        self.latent_norm = RMSNorm(latent_dim)");
    } else {
        code.push(`        self.n_kv = ${spec.n_kv_groups}  # K/V head sayisi (n_head: MHA, 1: MQA, arasi: GQA)`);
        linear('wk', 'n_embd', 'self.n_kv * self.head_dim');
        linear('wv', 'n_embd', 'self.n_kv * self.head_dim');
        if (qk) code.push("        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)");
    }
    linear('wo', 'n_embd', 'n_embd');
    code.push("    def forward(self, x, bias):  # bias: maske + pozisyon bias'i, (n_head, T, T)'ye yayilir");
    code.push("        B, T, C = x.shape");
    code.push("        split = lambda t, heads: t.view(B, T, heads, -1).transpose(1, 2)");
    code.push("        q = split(self.wq(x), self.n_head)");
    if (mla) {
        code.push("        latent = self.latent_norm(self.wdkv(x))");
        code.push("        k = split(self.wuk(latent), self.n_head)");
        code.push("        v = split(self.wuv(latent), self.n_head)");
        code.push("        k_rope = self.wkr(x).unsqueeze(1)  # tum head'ler paylasir");
        if (rope) {
            code.push("        if self.use_rope:");
            code.push("            q = torch.cat([q[..., :self.nope_dim], apply_rope(q[..., self.nope_dim:])], dim=-1)");
            code.push("            k_rope = apply_rope(k_rope)");
        }
        code.push("        k = torch.cat([k, k_rope.expand(-1, self.n_head, -1, -1)], dim=-1)");
    } else {
        code.push("        k, v = split(self.wk(x), self.n_kv), split(self.wv(x), self.n_kv)");
        if (spec.qk_norm === 'pre_rope') code.push("        q, k = self.q_norm(q), self.k_norm(k)");
        if (rope) code.push("        if self.use_rope: q, k = apply_rope(q), apply_rope(k)");
        if (spec.qk_norm === 'post_rope') code.push("        q, k = self.q_norm(q), self.k_norm(k)");
        code.push("        k, v = (t.repeat_interleave(self.n_head // self.n_kv, dim=1) for t in (k, v))");
    }
    code.push("        attn = F.softmax(q @ k.transpose(-2, -1) / self.head_dim ** 0.5 + bias, dim=-1)");
    if (dropout) code.push(`        attn = F.dropout(attn, ${dropout}, training=self.training)`);
    code.push("        return self.wo((attn @ v).transpose(1, 2).reshape(B, T, C))\n");
    return code;
}

const PT_ACTIVATIONS = {
    swiglu: ['SwiGLUMLP', 'F.silu(GATE)'], glu: ['GLUMLP', 'torch.sigmoid(GATE)'], geglu: ['GEGLUMLP', "F.gelu(GATE, approximate='tanh')"],
    relu: ['ReLUMLP', 'F.relu(GATE)'], gelu: ['GELUMLP', "F.gelu(GATE, approximate='tanh')"],
};

function ptMlp(kind) {
    const moe = kind === 'moe';
    const [cls, act] = PT_ACTIVATIONS[moe ? 'swiglu' : kind];
    const code = [`class ${cls}(nn.Module):`, "    def __init__(self, n_embd, hidden_dim):", "        super().__init__()"];
    if (moe || isGatedMlp(kind)) {
        code.push("        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=False)");
        code.push("        self.w_up = nn.Linear(n_embd, hidden_dim, bias=False)");
        code.push("        self.w_down = nn.Linear(hidden_dim, n_embd, bias=False)");
        code.push("    def forward(self, x):");
        code.push(`        return self.w_down(${act.replace('GATE', 'self.w_gate(x)')} * self.w_up(x))\n`);
    } else {
        code.push("        self.w1 = nn.Linear(n_embd, hidden_dim, bias=False)");
        code.push("        self.w2 = nn.Linear(hidden_dim, n_embd, bias=False)");
        code.push("    def forward(self, x):");
        code.push(`        return self.w2(${act.replace('GATE', 'self.w1(x)')})\n`);
    }
    if (moe) {
        code.push("class MoE(nn.Module):");
        code.push("    def __init__(self, n_embd, hidden_dim, n_experts, n_active, n_shared):");
        code.push("        super().__init__()");
        code.push("        self.n_active = n_active");
        code.push("        self.router = nn.Linear(n_embd, n_experts, bias=False)");
        code.push(`        self.experts = nn.ModuleList([${cls}(n_embd, hidden_dim) for _ in range(n_experts)])`);
        code.push(`        self.shared = nn.ModuleList([${cls}(n_embd, hidden_dim) for _ in range(n_shared)])`);
        code.push("    def forward(self, x):");
        code.push("        scores, chosen = self.router(x).topk(self.n_active, dim=-1)");
        code.push("        gates = scores.softmax(dim=-1)");
        code.push("        out = torch.zeros_like(x)");
        code.push("        for e, expert in enumerate(self.experts):");
        code.push("            picked = chosen == e");
        code.push("            tokens = picked.any(dim=-1)  # bu uzmani secen tokenlar");
        code.push("            if tokens.any(): out[tokens] = out[tokens] + (gates * picked).sum(-1, keepdim=True)[tokens] * expert(x[tokens])");
        code.push("        for expert in self.shared: out = out + expert(x)");
        code.push("        return out\n");
    }
    return code;
}

function ptMlpInstance(kind, spec) {
    if (kind !== 'moe') return `${PT_ACTIVATIONS[kind][0]}(n_embd, 4 * n_embd)`;
    return `MoE(n_embd, ${spec.expert_dim}, n_experts=${spec.n_experts}, n_active=${spec.n_active_experts}, n_shared=${spec.n_shared_experts})`;
}

function ptBlock(spec, dropout) {
    const Norm = ptNormClass(spec.norm_type);
    const rope = usesRope(spec.pos_type);
    const parallel = spec.residual_type === 'parallel';
    const pre = spec.norm_pos !== 'post' && !parallel;
    const post = spec.norm_pos !== 'pre';
    const code = ["class TransformerBlock(nn.Module):", `    def __init__(self, n_embd, n_head${rope ? ', use_rope' : ''}):`, "        super().__init__()"];
    if (parallel) code.push(`        self.norm = ${Norm}(n_embd, eps=ln_eps)`);
    if (pre) code.push(`        self.norm1, self.norm2 = ${Norm}(n_embd, eps=ln_eps), ${Norm}(n_embd, eps=ln_eps)`);
    if (post) code.push(`        self.post_norm1, self.post_norm2 = ${Norm}(n_embd, eps=ln_eps), ${Norm}(n_embd, eps=ln_eps)`);
    code.push(`        self.attn = Attention(n_embd, n_head${rope ? ', use_rope' : ''})`, `        self.mlp = ${ptMlpInstance(spec.mlp_type, spec)}`);
    if (dropout) code.push(`        self.drop = nn.Dropout(${dropout})`);
    code.push("    def forward(self, x, bias):");
    if (parallel) {
        code.push("        h = self.norm(x)  # paralel residual: attention ve MLP ayni norm'dan beslenir");
        code.push("        return x + self.attn(h, bias) + self.mlp(h)\n");
        return code;
    }
    [['1', x => `self.attn(${x}, bias)`], ['2', x => `self.mlp(${x})`]].forEach(([i, sub]) => {
        let out = sub(pre ? `self.norm${i}(x)` : 'x');
        if (dropout) out = `self.drop(${out})`;
        if (spec.norm_pos === 'post' || spec.norm_pos === 'sandwich') out = `self.post_norm${i}(${out})`;
        code.push(spec.norm_pos === 'sandwich_residual' ? `        x = self.post_norm${i}(x + ${out})` : `        x = x + ${out}`);
    });
    code.push("        return x\n");
    return code;
}

// Maske ve pozisyon bias'i: attention skorlarina eklenir
function ptAttnBias(spec, encoder) {
    const code = ["    def attn_bias(self, T, li, n_head, device):"];
    if (encoder) return [...code, "        return torch.zeros(1, T, T, device=device)  # cift yonlu: maske yok"];
    code.push("        pos = torch.arange(T, device=device)");
    code.push("        dist = pos[:, None] - pos[None, :]  # sorgu konumu - anahtar konumu");
    code.push("        visible = dist >= 0");
    if (spec.sliding_window > 0) {
        const sliding = spec.full_attn_interval > 0 ? `if (li + 1) % ${spec.full_attn_interval} != 0: ` : '';
        code.push(`        ${sliding}visible = visible & (dist < ${spec.sliding_window})  # kayan pencere`);
    }
    code.push("        bias = torch.zeros(1, T, T, device=device).masked_fill(~visible, float('-inf'))");
    if (spec.pos_type === 'alibi') {
        code.push("        slopes = 2 ** (-8.0 * torch.arange(1, n_head + 1, device=device) / n_head)");
        code.push("        bias = bias - slopes[:, None, None] * dist.clamp(min=0)  # ALiBi");
    } else if (spec.pos_type === 'relative_position_bias') {
        code.push(`        bias = bias + self.rel_bias[:n_head, dist.clamp(0, ${REL_BIAS_BUCKETS - 1})]`);
    }
    code.push("        return bias");
    return code;
}

function ptModel(spec, encoder, typeVocab) {
    const Norm = ptNormClass(spec.norm_type);
    const rope = usesRope(spec.pos_type);
    const code = ["class LLMModel(nn.Module):", "    def __init__(self, vocab_size, n_embd, block_size, n_layer, n_head):", "        super().__init__()"];
    code.push("        self.n_layer, self.n_head = n_layer, n_head");
    code.push("        self.wte = nn.Embedding(vocab_size, n_embd)");
    if (spec.learned_pos) code.push("        self.wpe = nn.Embedding(block_size, n_embd)");
    if (typeVocab) code.push(`        self.wte_type = nn.Embedding(${typeVocab}, n_embd)`);
    if (spec.pos_type === 'relative_position_bias') code.push(`        self.rel_bias = nn.Parameter(torch.zeros(n_head, ${REL_BIAS_BUCKETS}))`);
    const ropeArg = !rope ? '' : spec.nope_interval > 0 ? `, use_rope=(li + 1) % ${spec.nope_interval} != 0` : ', use_rope=True';
    code.push(`        self.blocks = nn.ModuleList([TransformerBlock(n_embd, n_head${ropeArg}) for li in range(n_layer)])`);
    code.push(`        self.norm_f = ${Norm}(n_embd, eps=ln_eps)`);
    code.push("        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)");
    if (spec.tie_embeddings === 'on') code.push("        self.lm_head.weight = self.wte.weight  # bagli embedding");
    if (spec.looped) code.push(`        self.loop_count, self.loop_prelude, self.loop_coda = ${spec.loop_count}, ${spec.loop_prelude}, ${spec.loop_coda}`);
    if (spec.looped && spec.loop_inject === 'concat') code.push("        self.loop_adapter = nn.Linear(2 * n_embd, n_embd, bias=False)");
    if (spec.gated) code.push("        self.exit_gate = nn.Linear(n_embd, 1)", `        self.exit_threshold = ${spec.exit_threshold}`);

    code.push(...ptAttnBias(spec, encoder));
    const embed = ["        B, T = idx.shape", "        x = self.wte(idx)" + (spec.learned_pos ? " + self.wpe(torch.arange(T, device=idx.device))" : "")];
    const biases = "        bias = [self.attn_bias(T, li, self.n_head, idx.device) for li in range(self.n_layer)]";
    if (!spec.looped) {
        code.push(`    def forward(self, idx${encoder ? ', token_types=None, pad=None' : ''}):`, ...embed);
        if (typeVocab) code.push("        x = x + self.wte_type(torch.zeros_like(idx) if token_types is None else token_types)");
        code.push(biases);
        if (encoder) code.push("        if pad is not None: bias = [b.masked_fill(pad[:, None, None, :], float('-inf')) for b in bias]  # dolgu tokenlari gorulmez");
        code.push("        for li, block in enumerate(self.blocks): x = block(x, bias[li])");
        code.push("        return self.lm_head(self.norm_f(x))\n");
        return code;
    }
    code.push(spec.gated ? "    def forward_exits(self, idx):" : "    def forward(self, idx):");
    code.push("        # Looped Transformer: ortadaki katmanlar ayni agirliklarla loop_count tur calisir");
    code.push(...embed, biases);
    code.push("        core = range(self.loop_prelude, self.n_layer - self.loop_coda)");
    if (spec.loop_prelude > 0) code.push("        for li in range(self.loop_prelude): x = self.blocks[li](x, bias[li])");
    if (spec.loop_inject !== 'none') code.push("        x_in = x  # her turda yeniden verilen girdi");
    if (spec.loop_inject === 'concat') code.push("        x = torch.zeros_like(x)  # dongu durumu sifirdan baslar");
    if (spec.gated) code.push("        logits_list, exit_probs, remaining = [], [], 1.0");
    code.push("        for r in range(self.loop_count):");
    if (spec.loop_inject === 'add') code.push("            if r > 0: x = x + x_in");
    if (spec.loop_inject === 'concat') code.push("            x = self.loop_adapter(torch.cat([x, x_in], dim=-1))");
    code.push("            for li in core: x = self.blocks[li](x, bias[li])");
    if (!spec.gated) {
        if (spec.loop_coda > 0) {
            code.push("        x = self.norm_f(x)");
            code.push("        for li in range(self.n_layer - self.loop_coda, self.n_layer): x = self.blocks[li](x, bias[li])");
        }
        code.push("        return self.lm_head(self.norm_f(x))\n");
        return code;
    }
    code.push("            x = self.norm_f(x)");
    code.push("            logits_list.append(self.lm_head(x))");
    code.push("            stop = torch.sigmoid(self.exit_gate(x)).squeeze(-1)");
    code.push("            exit_probs.append(remaining * stop if r < self.loop_count - 1 else remaining)");
    code.push("            remaining = remaining * (1 - stop)");
    code.push("        return torch.stack(logits_list), torch.stack(exit_probs)  # (tur, B, T, vocab), (tur, B, T)");
    code.push("    def forward(self, idx):");
    code.push("        # Her token icin birikimli cikis olasiligi esigi gecen ilk turun logit'leri");
    code.push("        logits, probs = self.forward_exits(idx)");
    code.push("        reached = probs.cumsum(0) >= self.exit_threshold");
    code.push("        reached[-1] = True");
    code.push("        first = reached.int().argmax(0)");
    code.push("        return logits.gather(0, first[None, ..., None].expand(1, -1, -1, logits.shape[-1]))[0]\n");
    code.push("def exit_loss(logits, probs, targets, beta=0.05):");
    code.push("    # Ouro: tur kayiplari cikis olasiligiyla agirliklandirilir, entropi odullendirilir");
    code.push("    ce = torch.stack([F.cross_entropy(l.transpose(1, 2), targets, reduction='none') for l in logits])");
    code.push("    return (probs * ce + beta * probs * (probs + 1e-9).log()).sum(0)[targets >= 0].mean()  # dolgu haric\n");
    return code;
}

// Tekil node'lar: her node girdisini tuvalde bagli oldugu node'dan alir
function ptChainModel(model) {
    const { spec, body } = model;
    const classes = new Map();  // sinif govdesi -> ad; ayni ayarli attention'lar bir sinifi paylasir
    const code = [], layers = [], norms = [], forward = [];
    const vars = { [model.embeddingId]: 'x0' };
    let n = 0;
    body.forEach(node => {
        const input = i => vars[node.sources[i][0]];
        if (node.name === 'output') { forward.push(`        return self.lm_head(${input(1)})\n`); return; }
        if (POSITION_NODES.includes(node.name)) { vars[node.id] = input(1); return; }  // attention icinde uygulanir
        let expr;
        if (NORM_TYPES.includes(node.name)) {
            expr = `self.norms[${norms.length}](${input(1)})`;
            norms.push(`${ptNormClass(node.name)}(n_embd, eps=ln_eps)`);
        } else if (node.name === 'residual_add') {
            expr = `${input(1)} + ${input(2)}  # residual`;
        } else if (ATTN_FUNCTIONS[node.name]) {
            const key = ptAttention(node.spec).join("\n");
            if (!classes.has(key)) {
                classes.set(key, 'Attention' + (classes.size > 0 ? classes.size + 1 : ''));
                code.push(...ptAttention(node.spec, classes.get(key)));
            }
            expr = `self.layers[${layers.length}](${input(1)}, self.attn_bias(T, 0, ${node.spec.n_head}, idx.device))`;
            layers.push(`${classes.get(key)}(n_embd, ${node.spec.n_head}${usesRope(spec.pos_type) ? ', use_rope=True' : ''})`);
        } else {
            expr = `self.layers[${layers.length}](${input(1)})`;
            layers.push(node.name === 'linear' ? 'nn.Linear(n_embd, n_embd, bias=False)' : ptMlpInstance(node.name, node.spec));
        }
        vars[node.id] = `x${++n}`;
        forward.push(`        x${n} = ${expr}`);
    });
    const names = body.map(node => node.name);
    MLP_TYPES.filter(t => names.includes(t) && !(t === 'swiglu' && names.includes('moe'))).forEach(t => code.push(...ptMlp(t)));
    const list = (name, items) => [`        self.${name} = nn.ModuleList([`, ...items.map(item => `            ${item},`), "        ])"];
    code.push("class LLMModel(nn.Module):", "    def __init__(self, vocab_size, n_embd, block_size):", "        super().__init__()");
    code.push("        self.wte = nn.Embedding(vocab_size, n_embd)");
    if (spec.learned_pos) code.push("        self.wpe = nn.Embedding(block_size, n_embd)");
    if (spec.pos_type === 'relative_position_bias') code.push(`        self.rel_bias = nn.Parameter(torch.zeros(${chainMaxHeads(model)}, ${REL_BIAS_BUCKETS}))`);
    code.push(...list('layers', layers), ...list('norms', norms));
    code.push("        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)");
    if (attnNodeCount(model) > 0) code.push(...ptAttnBias(spec, false));
    code.push("    def forward(self, idx):", "        B, T = idx.shape");
    code.push("        x0 = self.wte(idx)" + (spec.learned_pos ? " + self.wpe(torch.arange(T, device=idx.device))" : ""), ...forward);
    return code;
}

const PT_OPTIMIZERS = {
    adam: 'torch.optim.Adam(params, betas=(0.9, 0.99))',
    adamw: 'torch.optim.AdamW(params, betas=(0.9, 0.99), weight_decay=0.01)',
    sgd: 'torch.optim.SGD(params, momentum=0.9)',
    rmsprop: 'torch.optim.RMSprop(params, alpha=0.9)',
};

function ptTraining(model) {
    const { cfg, spec, kind } = model;
    const encoder = kind === 'encoder';
    const code = ["# --- 4. EGITIM ---", ...pyLearningRate(cfg), ""];
    code.push("def make_optimizer(params):  # ogrenme orani her adimda learning_rate(step) ile ayarlanir");
    code.push(`    return ${PT_OPTIMIZERS[cfg.optimizer]}\n`);
    code.push("batch_size = 16", "def get_batch(step):", "    # Satirlar farkli uzunlukta: kisalar BOS ile doldurulur, dolgunun hedefi -100 (loss'a girmez)");
    code.push("    batch = [docs[(step * batch_size + i) % len(docs)] for i in range(batch_size)]");
    if (encoder) code.push(
        "    rows = [([BOS] + tok.encode(doc) + [BOS])[:block_size] for doc in batch]",
        "    width = max(len(r) for r in rows)",
        "    idx = torch.tensor([r + [BOS] * (width - len(r)) for r in rows])",
        "    pad = torch.tensor([[i >= len(r) for i in range(width)] for r in rows])",
        "    # Maskeli dil modeli: tokenlarin ~%15'i (satir basina en az biri) gizlenir",
        "    chance = torch.rand(idx.shape).masked_fill(pad, 2.0)",
        "    if width > 1: chance[:, 0] = 2.0",
        "    hidden = (chance < 0.15) | (chance == chance.min(dim=1, keepdim=True).values)",
        "    return idx.masked_fill(hidden, MASK).to(device), idx.masked_fill(~hidden, -100).to(device), pad.to(device)\n");
    else code.push(
        "    rows = [([BOS] + tok.encode(doc) + [BOS])[:block_size + 1] for doc in batch]",
        "    width = max(len(r) for r in rows) - 1",
        "    idx = [r[:-1] + [BOS] * (width - len(r) + 1) for r in rows]",
        "    targets = [r[1:] + [-100] * (width - len(r) + 1) for r in rows]  # her token bir sonrakini tahmin eder",
        "    return torch.tensor(idx, device=device), torch.tensor(targets, device=device)\n");
    code.push("optimizer = make_optimizer(model.parameters())", "loss_history = []", "print('\\n--- Egitim Basliyor ---')", `for step in range(${cfg.train_steps}):`);
    code.push(encoder ? "    idx, targets, pad = get_batch(step)" : "    idx, targets = get_batch(step)");
    code.push(spec.gated ? "    loss = exit_loss(*model.forward_exits(idx), targets)"
        : `    loss = F.cross_entropy(model(idx${encoder ? ', pad=pad' : ''}).flatten(0, 1), targets.flatten())`);
    code.push("    optimizer.zero_grad()", "    loss.backward()", "    for group in optimizer.param_groups: group['lr'] = learning_rate(step)", "    optimizer.step()");
    code.push("    loss_history.append(loss.item())", "    print(f'Adim {step+1:2d} | Loss: {loss.item():.4f}')\n");
    return code;
}

function ptInference(model) {
    const code = ["# --- 5. METIN URETME ---", "@torch.no_grad()"];
    if (model.kind === 'encoder') {
        code.push(...pyFillMasks({ setup: ["    model.eval()"], logits: "model(torch.tensor([ids], device=device))[0]", score: "logits[i, v].item()" }), ...PY_FILL_EXAMPLE);
        return code;
    }
    code.push(
        "def generate(prompt='', max_tokens=30, temperature=0.8):",
        "    model.eval()",
        "    ids = [BOS] + tok.encode(prompt)",
        "    for _ in range(max_tokens):");
    if (model.spec.learned_pos) code.push("        if len(ids) > block_size: break  # ogrenilen pozisyon tablosu block_size'da biter");
    code.push(
        "        logits = model(torch.tensor([ids], device=device))[0, -1] / max(temperature, 0.01)",
        "        token_id = torch.multinomial(F.softmax(logits, dim=-1), 1).item()",
        "        if token_id == BOS: break  # model metni bitirdi",
        "        ids.append(token_id)",
        "    return tok.decode(ids)\n",
        "print('\\n--- Uretilen Metin ---')",
        "print('Sonuc:', generate(max_tokens=15))");
    return code;
}

function generatePyTorchCode() {
    const model = readCanvasModel();
    if (model.errors.length > 0) { showModelErrors(model.errors); return; }
    const { cfg, spec, kind } = model;
    const chain = kind === 'chain', encoder = kind === 'encoder';
    const names = chain ? model.body.map(n => n.name) : [spec.norm_type, spec.attn_type];
    const needsRmsNorm = names.includes('rmsnorm') || names.includes('multi_head_latent_attention') || spec.qk_norm !== 'none';
    const code = [
        "# LLM Mimari Olusturucu tarafindan uretilen PyTorch kodu",
        "import os, math, random, re",
        "try:",
        "    import torch",
        "except ImportError:",
        "    raise SystemExit('PyTorch kurulu degil. Kurmak icin: pip install torch')",
        "import torch.nn as nn",
        "import torch.nn.functional as F",
        "random.seed(42); torch.manual_seed(42)",
        "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n",
        ...pyTokenizer(model).map(line => line.replace('# --- 3.', '# --- 1.')),
        ...pyDataset(model).map(line => line.replace('# --- 4.', '# --- 2.')),
        "# --- 3. MODEL ---",
        `n_embd = ${cfg.n_embd}`, `block_size = ${cfg.block_size}`,
    ];
    if (!chain) code.push(`n_layer = ${cfg.n_layer}`, `n_head = ${spec.n_head}`);
    code.push(`ln_eps = ${encoder ? cfg.layer_norm_eps : 1e-5}\n`, ...ptHelpers(spec, needsRmsNorm));
    if (chain) code.push(...ptChainModel(model));
    else code.push(...ptAttention(spec, 'Attention', encoder ? cfg.attention_probs_dropout_prob : 0), ...ptMlp(spec.mlp_type),
                   ...ptBlock(spec, encoder ? cfg.hidden_dropout_prob : 0), ...ptModel(spec, encoder, encoder ? cfg.type_vocab_size : 0));
    code.push(`model = LLMModel(vocab_size, n_embd, block_size${chain ? '' : ', n_layer, n_head'})`);
    code.push("for p in model.parameters():");
    code.push(`    if p.dim() > 1: nn.init.normal_(p, std=${encoder ? cfg.initializer_range : 0.08})  # agirlik matrisleri; normlar 1'den baslar`);
    code.push("model.to(device)", "print(f'Vocab: {vocab_size}, Cihaz: {device}, Parametre: {sum(p.numel() for p in model.parameters()):,}')\n");
    code.push(...ptTraining(model), ...ptInference(model));
    if (model.warnings.length > 0) code.push("", ...model.warnings.map(w => "# UYARI: " + w));
    showCode('pt', code, 'Uretilen PyTorch Kodu');
}
