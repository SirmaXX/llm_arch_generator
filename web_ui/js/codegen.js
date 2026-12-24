// Saf Python uretici: autograd, tokenizer, veri, egitim ve metin uretme.
// Modelin kendisi codegen_model.js'ten, PyTorch ciktisi codegen_pytorch.js'ten gelir.

let shownCodeKind = null;  // panelde gorunen: 'py' | 'pt' | 'error'

function showCode(kind, lines, title) {
    shownCodeKind = kind;
    const output = document.getElementById('code-output');
    output.textContent = lines.join("\n");
    document.getElementById('code-panel').style.display = 'flex';
    document.getElementById('code-panel-title').textContent = title;
    if (window.hljs) { output.removeAttribute('data-highlighted'); hljs.highlightElement(output); }
}

function showModelErrors(errors) {
    showCode('error', ["# HATA: Bu tuvalden calisan bir model uretilemez:", ...errors.map(e => "#  - " + e)], 'Kod uretilemedi');
}

const PY_AUTOGRAD = `# --- 1. OTOMATIK TUREV (AUTOGRAD) ---
class Value:
    # Bir sayi, gradyani ve onu ureten islemin yerel turevleri
    __slots__ = ('data', 'grad', '_children', '_local_grads')
    def __init__(self, data, children=(), local_grads=()):
        self.data, self.grad, self._children, self._local_grads = data, 0, children, local_grads
    def __add__(self, o): o = o if isinstance(o, Value) else Value(o); return Value(self.data + o.data, (self, o), (1, 1))
    def __radd__(self, o): return self + o
    def __mul__(self, o): o = o if isinstance(o, Value) else Value(o); return Value(self.data * o.data, (self, o), (o.data, self.data))
    def __rmul__(self, o): return self * o
    def __neg__(self): return self * -1
    def __sub__(self, o): return self + (-o)
    def __rsub__(self, o): return o + (-self)
    def __pow__(self, o): return Value(self.data**o, (self,), (o * self.data**(o-1),))
    def __truediv__(self, o): return self * o**-1
    def __rtruediv__(self, o): return o * self**-1
    def exp(self): e = math.exp(self.data); return Value(e, (self,), (e,))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def relu(self): return Value(max(0.0, self.data), (self,), (float(self.data > 0),))
    def tanh(self): t = math.tanh(self.data); return Value(t, (self,), (1 - t*t,))
    def sigmoid(self): s = 0.5 * (1 + math.tanh(self.data / 2)); return Value(s, (self,), (s * (1 - s),))
    def backward(self):
        # Yinelemeli (stack) siralama: derin ve dongulu modellerde ozyineleme siniri asilmaz
        topo, visited, stack = [], set(), [(self, False)]
        while stack:
            v, children_done = stack.pop()
            if children_done: topo.append(v)
            elif v not in visited:
                visited.add(v)
                stack.append((v, True))
                stack.extend((c, False) for c in v._children if c not in visited)
        self.grad = 1.0
        for v in reversed(topo):
            for c, lg in zip(v._children, v._local_grads): c.grad += lg * v.grad

def dot(xs, ys):
    # sum(x * y) tek dugumde: carpma ve toplama basina ayri Value olusmaz, egitim hizlanir
    a, b = [x.data for x in xs], [y.data for y in ys]
    return Value(sum(map(operator.mul, a, b)), (*xs, *ys), (*b, *a))

def cross_entropy(logits, target):
    # -log(softmax(logits)[target]); gradyani dogrudan p - y oldugu icin tek dugum yeter
    top = max(l.data for l in logits)
    exps = [math.exp(l.data - top) for l in logits]
    total = sum(exps)
    return Value(math.log(total) + top - logits[target].data, logits, [e / total - (i == target) for i, e in enumerate(exps)])
`.split("\n");

const PY_BASICS = `def linear(x, w):
    return [dot(row, x) for row in w]

def softmax(logits):
    top = max(l.data for l in logits)
    exps = [(l - top).exp() for l in logits]
    total = sum(exps)
    return [e / total for e in exps]
`.split("\n");

// Tokenizer sinifi: python_core/components/tokenizer.py'deki test edilen kodun aynisi
function pyTokenizer(model) {
    return ["# --- 3. TOKENIZER ---", TOKENIZER_SOURCES[model.tokenizer.name].source + "\n"];
}

function pyDataset(model) {
    const args = Object.entries(model.tokenizer.params).map(([name, value]) => `, ${name}=${value}`).join('');
    const code = [
        "# --- 4. VERI SETI ---",
        `DATASET_FILE = os.environ.get('LLM_DATASET', ${JSON.stringify(currentDataset || 'names.txt')})`,
        "paths = [p for p in (os.path.join('datasets', DATASET_FILE), DATASET_FILE) if os.path.isfile(p)]",
        "docs = [line.strip() for line in open(paths[0], encoding='utf-8', errors='ignore') if line.strip()] if paths else []",
        "if not docs:",
        "    print(f'UYARI: {DATASET_FILE} bulunamadi ya da bos; ornek metinlerle devam ediliyor')",
        "    docs = ['hello world', 'test llm', 'ai model', 'python code']",
        `tok = ${TOKENIZER_SOURCES[model.tokenizer.name].class}(docs${args})`,
        "BOS = tok.BOS  # dizi basi/sonu isareti",
    ];
    if (model.kind === 'encoder') code.push("MASK = tok.vocab_size  # gizlenen tokenin yerine konan isaret", "vocab_size = tok.vocab_size + 1\n");
    else code.push("vocab_size = tok.vocab_size\n");
    return code;
}

function pyLearningRate(cfg) {
    const steps = cfg.train_steps;
    const warmup = Math.min(cfg.warmup_steps, steps - 1);
    const factor = {
        constant: "1.0",
        linear: `1 - step / ${steps}`,
        cosine: `0.5 * (1 + math.cos(math.pi * step / ${steps}))`,
        warmup_cosine: (warmup > 0 ? `(step + 1) / ${warmup} if step < ${warmup} else ` : '') + `0.5 * (1 + math.cos(math.pi * (step - ${warmup}) / ${steps - warmup}))`,
        step_decay: `0.5 ** (step // ${Math.max(1, Math.floor(steps / 4))})`,
    }[cfg.lr_schedule];
    return ["def learning_rate(step):", `    return ${cfg.learning_rate} * (${factor})  # ${cfg.lr_schedule}`];
}

// Optimizer adimi: PyTorch ciktisindaki torch.optim ayarlariyla ayni sonucu verir
function pyOptimizer(cfg) {
    const adam = ["        m[i] = 0.9 * m[i] + 0.1 * p.grad", "        v_opt[i] = 0.99 * v_opt[i] + 0.01 * p.grad**2",
                  "        m_hat, v_hat = m[i] / (1 - 0.9 ** (step + 1)), v_opt[i] / (1 - 0.99 ** (step + 1))"];
    const update = {
        adam: [...adam, "        p.data -= lr * m_hat / (v_hat**0.5 + 1e-8)"],
        adamw: [...adam, "        p.data -= lr * (m_hat / (v_hat**0.5 + 1e-8) + 0.01 * p.data)  # weight decay"],
        sgd: ["        v_opt[i] = 0.9 * v_opt[i] + p.grad  # momentum", "        p.data -= lr * v_opt[i]"],
        rmsprop: ["        v_opt[i] = 0.9 * v_opt[i] + 0.1 * p.grad**2", "        p.data -= lr * p.grad / (v_opt[i]**0.5 + 1e-8)"],
    }[cfg.optimizer];
    return ["    # optimizer adimi", "    for i, p in enumerate(params):", ...update, "        p.grad = 0"];
}

function pyTraining(model) {
    const { cfg, spec } = model;
    const code = ["# --- 7. EGITIM ---", ...pyLearningRate(cfg), ""];
    code.push("m, v_opt = [0.0] * len(params), [0.0] * len(params)  # optimizer'in hareketli ortalamalari");
    code.push("loss_history = []", "print('\\n--- Egitim Basliyor ---')", `for step in range(${cfg.train_steps}):`);
    code.push("    tokens = [BOS] + tok.encode(docs[step % len(docs)]) + [BOS]");
    if (model.kind === 'encoder') code.push(
        "    # Maskeli dil modeli: tokenlarin ~%15'i (en az biri) gizlenir, model onlari tahmin eder",
        "    tokens = tokens[:block_size]",
        "    candidates = range(1, len(tokens)) if len(tokens) > 1 else [0]",
        "    hidden = [i for i in candidates if random.random() < 0.15] or [random.choice(candidates)]",
        "    logits = forward([MASK if i in hidden else t for i, t in enumerate(tokens)])",
        "    losses = [cross_entropy(logits[i], tokens[i]) for i in hidden]");
    else code.push(
        "    clear_cache()",
        "    losses = []",
        "    for pos_id in range(min(block_size, len(tokens) - 1)):  # her token bir sonrakini tahmin eder",
        ...(spec.gated ? [
            "        # Ouro: her turun kaybi cikis olasiligiyla agirliklandirilir, entropi odullendirilir",
            "        logits_list, exit_probs = forward_exits(tokens[pos_id], pos_id)",
            "        losses.append(sum(p * cross_entropy(l, tokens[pos_id + 1]) + exit_beta * p * (p + 1e-9).log() for l, p in zip(logits_list, exit_probs)))",
        ] : ["        losses.append(cross_entropy(forward(tokens[pos_id], pos_id), tokens[pos_id + 1]))"]));
    code.push("    loss = sum(losses) / len(losses)", "    loss.backward()", "    lr = learning_rate(step)", ...pyOptimizer(cfg));
    code.push("    loss_history.append(loss.data)", "    print(f'Adim {step+1:2d} | Loss: {loss.data:.4f}')\n");
    return code;
}

// Encoder'in metin uretmesi: '_' yerine en olasi tokeni koyar (saf Python ve PyTorch ortak)
function pyFillMasks(predict) {
    return [
        "def generate(prompt='', max_tokens=30, temperature=0.8):",
        "    # Encoder soldan saga metin uretmez; metindeki '_' yerlerini en olasi tokenla doldurur",
        ...predict.setup,
        "    ids = [BOS]",
        "    for i, part in enumerate((prompt if '_' in prompt else prompt + '_').split('_')):",
        "        if i > 0: ids.append(MASK)",
        "        ids += tok.encode(part)",
        "    ids = ids[:block_size]",
        `    logits = ${predict.logits}`,
        `    return tok.decode([max(range(BOS), key=lambda v: ${predict.score}) if t == MASK else t for i, t in enumerate(ids)])\n`,
    ];
}

const PY_FILL_EXAMPLE = [
    "print('\\n--- Maske Doldurma ---')",
    "example = docs[0][:block_size - 1]",
    "example = example[:len(example) // 2] + '_' + example[len(example) // 2 + 1:]",
    "print('Giris:', example)",
    "print('Sonuc:', generate(example))",
];

function pyInference(model) {
    const code = ["# --- 8. METIN URETME ---"];
    if (model.kind === 'encoder') {
        code.push(...pyFillMasks({ setup: ["    global training", "    training = False"], logits: "forward(ids)", score: "logits[i][v].data" }), ...PY_FILL_EXAMPLE);
        return code;
    }
    code.push("def generate(prompt='', max_tokens=30, temperature=0.8):");
    code.push("    # Prompt KV cache'e islenir, sonra her adimda bir token orneklenir");
    code.push("    clear_cache()", "    ids = [BOS] + tok.encode(prompt)", "    total = len(ids) + max_tokens");
    if (model.spec.learned_pos) code.push("    total = min(total, block_size + 1)  # ogrenilen pozisyon tablosu block_size'da biter");
    code.push(
        "    for pos_id in range(total - 1):",
        "        logits = forward(ids[pos_id], pos_id)",
        "        if pos_id + 1 < len(ids): continue  # prompt henuz bitmedi",
        "        probs = softmax([l / max(temperature, 0.01) for l in logits])",
        "        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]",
        "        if token_id == BOS: break  # model metni bitirdi",
        "        ids.append(token_id)",
        "    return tok.decode(ids)\n",
        "print('\\n--- Uretilen Metin ---')",
        "print('Sonuc:', generate(max_tokens=15))");
    return code;
}

function generateCode() {
    const model = readCanvasModel();
    if (model.errors.length > 0) { showModelErrors(model.errors); return; }
    const { cfg, spec, kind } = model;
    const chain = kind === 'chain', encoder = kind === 'encoder';
    const names = chain ? model.body.map(n => n.name) : [];
    const attnKinds = new Set(chain ? names.filter(t => ATTN_FUNCTIONS[t]) : encoder ? [] : [spec.attn_type]);
    const mlpKinds = new Set(chain ? names.filter(t => MLP_TYPES.includes(t)) : [spec.mlp_type]);
    const normKinds = new Set(chain ? names.filter(t => NORM_TYPES.includes(t)) : [spec.norm_type]);
    // QK-Norm ve MLA, blok normu ne olursa olsun RMSNorm kullanir
    if (spec.qk_norm !== 'none' || attnKinds.has('multi_head_latent_attention')) normKinds.add('rmsnorm');

    const code = [
        "# LLM Mimari Olusturucu tarafindan uretilen kod",
        "# Bagimlisiz, saf Python (Karpathy micrograd tarzi)\n",
        "import os, math, operator, random, re",
        "random.seed(42)\n",
        ...PY_AUTOGRAD,
        "# --- 2. YARDIMCI FONKSIYONLAR ---",
        ...PY_BASICS,
        ...pyNormFunctions(normKinds),
        ...pyMlpFunctions(mlpKinds),
    ];
    if (attnKinds.size > 0 || encoder) code.push(...pyAttentionHelpers(spec));
    attnKinds.forEach(name => code.push(...pyAttentionFunction(name, spec)));
    code.push(...pyTokenizer(model), ...pyDataset(model));

    code.push("# --- 5. MODEL PARAMETRELERI ---");
    code.push(`n_embd = ${cfg.n_embd}`, `block_size = ${cfg.block_size}`, `n_layer = ${chain ? 1 : cfg.n_layer}`);
    code.push(`init_std = ${encoder ? cfg.initializer_range : 0.08}`, `ln_eps = ${encoder ? cfg.layer_norm_eps : 1e-5}`);
    code.push("matrix = lambda nout, nin: [[Value(random.gauss(0, init_std)) for _ in range(nin)] for _ in range(nout)]");
    code.push(...(chain ? pyChainParameters(model) : pyModelParameters(spec, encoder ? cfg.type_vocab_size : 0)));
    code.push("print(f'Vocab: {vocab_size}, Katman: {n_layer}, Parametre: {len(params)}')\n");
    if (!encoder) {
        code.push(`n_slots = ${chain ? attnNodeCount(model) : countArchSpec(spec, 1).applications}${spec.looped ? "  # katman calisma sayisi (dongu turlari dahil)" : ""}`);
        code.push("keys = {i: [] for i in range(n_slots)}", "values = {i: [] for i in range(n_slots)}");
        code.push("def clear_cache():", "    for i in range(n_slots): keys[i] = []; values[i] = []\n");
    }
    code.push("# --- 6. FORWARD PASS ---");
    code.push(...(chain ? pyChainForward(model) : encoder ? pyEncoderForward(spec, cfg) : [...pyTransformerLayer(spec), ...pyForward(spec)]));
    code.push(...pyTraining(model), ...pyInference(model));
    if (model.warnings.length > 0) code.push("", ...model.warnings.map(w => "# UYARI: " + w));
    showCode('py', code, 'Uretilen Python Kodu');
}

function attnNodeCount(model) { return model.body.filter(n => ATTN_FUNCTIONS[n.name]).length; }
