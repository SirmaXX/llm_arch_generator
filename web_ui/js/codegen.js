function traceConnectedChain(exportData) {
    const dfNodes = exportData.drawflow.Home.data;
    const nodeIds = Object.keys(dfNodes);
    if (nodeIds.length === 0) return [];
    const outNeighbors = {};
    nodeIds.forEach(id => { outNeighbors[id] = []; });
    nodeIds.forEach(id => {
        const node = dfNodes[id];
        if (node.outputs) Object.values(node.outputs).forEach(out => { if (out.connections) out.connections.forEach(conn => outNeighbors[id].push(String(conn.node))); });
    });
    const startIds = nodeIds.filter(id => {
        const node = dfNodes[id];
        return !node.inputs || !Object.values(node.inputs).some(inp => inp.connections && inp.connections.length > 0);
    });
    if (startIds.length === 0) startIds.push(nodeIds.reduce((a, b) => dfNodes[a].pos_y < dfNodes[b].pos_y ? a : b));
    const visited = new Set();
    const chain = [];
    function dfs(id) {
        if (visited.has(id)) return;
        visited.add(id);
        const node = dfNodes[id];
        const inputConns = {};
        if (node.inputs) Object.entries(node.inputs).forEach(([inputId, inp]) => { if (inp.connections && inp.connections.length > 0) inputConns[inputId] = inp.connections.map(conn => ({ nodeId: String(conn.node), outputId: conn.output })); });
        chain.push({ ...node, inputConns });
        (outNeighbors[id] || []).forEach(nextId => dfs(nextId));
    }
    startIds.sort((a, b) => dfNodes[a].pos_y - dfNodes[b].pos_y);
    startIds.forEach(id => dfs(id));
    return chain;
}

function generateCode() {
    const exportData = editor.export();
    const dfNodes = traceConnectedChain(exportData);
    if (dfNodes.length === 0) {
        document.getElementById('code-output').textContent = "# HATA: Tuvale bagli node yok. Node'lari yesil baglantilarla birlestirin.";
        document.getElementById('code-panel').style.display = 'flex';
        return;
    }
    const cfg = getModelConfig();
    const nodeTypes = new Set(dfNodes.map(n => n.name));
    let tokenizerType = 'char';
    let tokenizerParams = {};
    dfNodes.forEach(n => {
        if (n.name === 'char_tokenizer') { tokenizerType = 'char'; }
        else if (n.name === 'bpe_tokenizer') { tokenizerType = 'bpe'; tokenizerParams.merge_count = (n.data && n.data.merge_count) || 100; }
        else if (n.name === 'wordpiece_tokenizer') { tokenizerType = 'wordpiece'; tokenizerParams.merge_count = (n.data && n.data.merge_count) || 100; }
        else if (n.name === 'unigram_tokenizer') { tokenizerType = 'unigram'; tokenizerParams.vocab_size = (n.data && n.data.vocab_size) || 200; }
        else if (n.name === 'sentencepiece_tokenizer') { tokenizerType = 'sentencepiece'; tokenizerParams.vocab_size = (n.data && n.data.vocab_size) || 200; tokenizerParams.merge_count = (n.data && n.data.merge_count) || 50; }
        else if (n.name === 'tiktoken_tokenizer') { tokenizerType = 'tiktoken'; tokenizerParams.merge_count = (n.data && n.data.merge_count) || 100; }
        else if (n.name === 'word_tokenizer') { tokenizerType = 'word'; }
        else if (n.name === 'minhash_tokenizer') { tokenizerType = 'minhash'; tokenizerParams.n_gram = (n.data && n.data.n_gram) || 3; tokenizerParams.n_sigs = (n.data && n.data.n_sigs) || 8; }
    });
    const hasTransformerBlock = nodeTypes.has('transformer_block');
    let blockConfig = null;
    if (hasTransformerBlock) {
        const blockNode = dfNodes.find(n => n.name === 'transformer_block');
        blockConfig = {
            norm_type: (blockNode.data && blockNode.data.norm_type) || 'rmsnorm',
            attn_type: (blockNode.data && blockNode.data.attn_type) || 'attention',
            mlp_type: (blockNode.data && blockNode.data.mlp_type) || 'swiglu',
            pos_type: (blockNode.data && blockNode.data.pos_type) || 'none',
            n_head: (blockNode.data && blockNode.data.n_head) || cfg.n_head,
            n_kv_groups: (blockNode.data && blockNode.data.n_kv_groups) || cfg.n_kv_groups,
        };
    }
    const hasGQA = nodeTypes.has('grouped_query_attention') || (blockConfig && blockConfig.attn_type === 'grouped_query_attention');
    const hasMQA = nodeTypes.has('multi_query_attention') || (blockConfig && blockConfig.attn_type === 'multi_query_attention');
    const hasAttn = nodeTypes.has('attention') || nodeTypes.has('grouped_query_attention') || nodeTypes.has('multi_query_attention') || hasTransformerBlock;
    const nLayer = cfg.n_layer || 1;
    const normType = blockConfig ? blockConfig.norm_type : (nodeTypes.has('rmsnorm') ? 'rmsnorm' : nodeTypes.has('batchnorm') ? 'batchnorm' : 'layernorm');
    const mlpType = blockConfig ? blockConfig.mlp_type : (nodeTypes.has('swiglu') ? 'swiglu' : nodeTypes.has('gelu') ? 'gelu' : nodeTypes.has('glu') ? 'glu' : nodeTypes.has('geglu') ? 'geglu' : 'relu');
    const attnType = blockConfig ? blockConfig.attn_type : (nodeTypes.has('grouped_query_attention') ? 'gqa' : nodeTypes.has('multi_query_attention') ? 'mqa' : 'mha');
    const chainNodes = dfNodes.filter(n => !n.name.includes('tokenizer'));
    let embeddingIdx = chainNodes.findIndex(n => n.name === 'embedding');
    let outputIdx = chainNodes.findIndex(n => n.name === 'output');
    if (embeddingIdx === -1) embeddingIdx = -1;
    if (outputIdx === -1) outputIdx = chainNodes.length;
    let code = [];
    code.push("# LLM Mimari Olusturucu tarafindan uretilen kod");
    code.push("# Bagimlisiz, saf Python (Karpathy micrograd tarzi)\n");
    code.push("import os, math, random");
    code.push("random.seed(42)\n");
    code.push("# --- 1. OTOMATIK TUREV (AUTOGRAD) ---");
    code.push("class Value:");
    code.push("    __slots__ = ('data', 'grad', '_children', '_local_grads')");
    code.push("    def __init__(self, data, children=(), local_grads=()):");
    code.push("        self.data, self.grad, self._children, self._local_grads = data, 0, children, local_grads");
    code.push("    def __add__(self, o): o = o if isinstance(o, Value) else Value(o); return Value(self.data + o.data, (self, o), (1, 1))");
    code.push("    def __radd__(self, o): return self + o");
    code.push("    def __mul__(self, o): o = o if isinstance(o, Value) else Value(o); return Value(self.data * o.data, (self, o), (o.data, self.data))");
    code.push("    def __rmul__(self, o): return self * o");
    code.push("    def __sub__(self, o): return self + (-o)");
    code.push("    def __rsub__(self, o): return o + (-self)");
    code.push("    def __truediv__(self, o): return self * o**-1");
    code.push("    def __rtruediv__(self, o): return o * self**-1");
    code.push("    def __pow__(self, o): return Value(self.data**o, (self,), (o * self.data**(o-1),))");
    code.push("    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))");
    code.push("    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))");
    code.push("    def __neg__(self): return self * -1");
    if (nodeTypes.has('relu') || mlpType === 'relu') code.push("    def relu(self): return Value(max(0.0, self.data), (self,), (float(self.data > 0),))");
    code.push("    def backward(self):");
    code.push("        topo, visited = [], set()");
    code.push("        def build(v):");
    code.push("            if v not in visited:");
    code.push("                visited.add(v)");
    code.push("                for c in v._children: build(c)");
    code.push("                topo.append(v)");
    code.push("        build(self)");
    code.push("        self.grad = 1.0");
    code.push("        for v in reversed(topo):");
    code.push("            for c, lg in zip(v._children, v._local_grads): c.grad += lg * v.grad\n");
    code.push("# --- 2. YARDIMCI FONKSIYONLAR ---");
    if (normType === 'rmsnorm' || nodeTypes.has('rmsnorm')) {
        code.push("def rmsnorm(x):");
        code.push("    ms = sum(xi * xi for xi in x) / len(x)");
        code.push("    scale = (ms + 1e-5) ** -0.5");
        code.push("    return [xi * scale for xi in x]\n");
    }
    if (normType === 'layernorm' || nodeTypes.has('layernorm')) {
        code.push("def layernorm(x):");
        code.push("    mean = sum(xi.data for xi in x) / len(x)");
        code.push("    var = sum((xi - mean) ** 2 for xi in x) / len(x)");
        code.push("    scale = (var + 1e-5) ** -0.5");
        code.push("    return [(xi - mean) * scale for xi in x]\n");
    }
    if (normType === 'batchnorm' || nodeTypes.has('batchnorm')) {
        code.push("def batchnorm(x):");
        code.push("    mean = sum(xi.data for xi in x) / len(x)");
        code.push("    var = sum((xi - mean) ** 2 for xi in x) / len(x)");
        code.push("    scale = (var + 1e-5) ** -0.5");
        code.push("    return [(xi - mean) * scale for xi in x]\n");
    }
    code.push("def linear(x, w):");
    code.push("    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]\n");
    code.push("def softmax(logits):");
    code.push("    max_val = max(val.data for val in logits)");
    code.push("    exps = [(val - max_val).exp() for val in logits]");
    code.push("    total = sum(exps)");
    code.push("    return [e / total for e in exps]\n");
    if (nodeTypes.has('residual_add')) {
        code.push("def residual_add(x1, x2):");
        code.push("    return [a + b for a, b in zip(x1, x2)]\n");
    }
    if (nodeTypes.has('parallel_residual')) {
        code.push("def parallel_residual(x, attn_out, mlp_out):");
        code.push("    return [a + b + c for a, b, c in zip(x, attn_out, mlp_out)]\n");
    }
    const actualNorm = blockConfig ? blockConfig.norm_type : normType;
    const actualAttn = blockConfig ? blockConfig.attn_type : attnType;
    const actualMlp = blockConfig ? blockConfig.mlp_type : mlpType;
    if (nodeTypes.has('swiglu') || actualMlp === 'swiglu') {
        code.push("def swiglu_mlp(x, w_gate, w_up, w_down):");
        code.push("    h_gate = linear(x, w_gate)");
        code.push("    h_up = linear(x, w_up)");
        code.push("    h_act = []");
        code.push("    for i in range(len(h_gate)):");
        code.push("        swish = h_gate[i] * (1 + (-h_gate[i]).exp())**-1");
        code.push("        h_act.append(swish * h_up[i])");
        code.push("    return linear(h_act, w_down)\n");
    }
    if (nodeTypes.has('relu') || actualMlp === 'relu') {
        code.push("def relu_mlp(x, w1, w2):");
        code.push("    h = linear(x, w1)");
        code.push("    h_act = [xi.relu() for xi in h]");
        code.push("    return linear(h_act, w2)\n");
    }
    if (nodeTypes.has('gelu') || actualMlp === 'gelu') {
        code.push("def gelu_mlp(x, w1, w2):");
        code.push("    h = linear(x, w1)");
        code.push("    h_act = []");
        code.push("    for xi in h:");
        code.push("        # GELU tanh-approx: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))");
        code.push("        inner = 0.7978845608028654 * (xi + 0.044715 * xi**3)");
        code.push("        e2z = (inner * 2).exp()");
        code.push("        tanh_val = (e2z - 1) / (e2z + 1)");
        code.push("        h_act.append(xi * 0.5 * (1 + tanh_val))");
        code.push("    return linear(h_act, w2)\n");
    }
    if (nodeTypes.has('glu') || actualMlp === 'glu') {
        code.push("def glu_mlp(x, w_gate, w_up, w_down):");
        code.push("    h_gate = linear(x, w_gate)");
        code.push("    h_up = linear(x, w_up)");
        code.push("    h_act = []");
        code.push("    for i in range(len(h_gate)):");
        code.push("        gate = (1 + (-h_gate[i]).exp())**-1  # sigmoid");
        code.push("        h_act.append(gate * h_up[i])");
        code.push("    return linear(h_act, w_down)\n");
    }
    if (nodeTypes.has('geglu') || actualMlp === 'geglu') {
        code.push("def geglu_mlp(x, w_gate, w_up, w_down):");
        code.push("    h_gate = linear(x, w_gate)");
        code.push("    h_up = linear(x, w_up)");
        code.push("    h_act = []");
        code.push("    for xi in h_gate:");
        code.push("        inner = 0.7978845608028654 * (xi + 0.044715 * xi**3)");
        code.push("        e2z = (inner * 2).exp()");
        code.push("        tanh_val = (e2z - 1) / (e2z + 1)");
        code.push("        h_act.append(xi * 0.5 * (1 + tanh_val))");
        code.push("    h_act = [h_act[i] * h_up[i] for i in range(len(h_up))]");
        code.push("    return linear(h_act, w_down)\n");
    }
    const attnNHead = blockConfig ? blockConfig.n_head : cfg.n_head;
    const attnNKvGroups = blockConfig ? blockConfig.n_kv_groups : cfg.n_kv_groups;
    if (hasAttn || nodeTypes.has('attention')) {
        code.push("def multi_head_attention(x, wq, wk, wv, wo, keys, values, li, n_head=" + attnNHead + "):");
        code.push("    n_embd = len(x)");
        code.push("    head_dim = n_embd // n_head");
        code.push("    q = linear(x, wq)");
        code.push("    k = linear(x, wk)");
        code.push("    v = linear(x, wv)");
        code.push("    keys[li].append(k)");
        code.push("    values[li].append(v)");
        code.push("    x_attn = []");
        code.push("    for h in range(n_head):");
        code.push("        hs = h * head_dim");
        code.push("        q_h = q[hs:hs+head_dim]");
        code.push("        k_h_all = [ki[hs:hs+head_dim] for ki in keys[li]]");
        code.push("        v_h_all = [vi[hs:hs+head_dim] for vi in values[li]]");
        code.push("        attn_logits = [sum(q_h[j] * k_h_all[t][j] for j in range(head_dim)) / (head_dim ** 0.5) for t in range(len(k_h_all))]");
        code.push("        attn_weights = softmax(attn_logits)");
        code.push("        head_out = [sum(attn_weights[t] * v_h_all[t][j] for t in range(len(v_h_all))) for j in range(head_dim)]");
        code.push("        x_attn.extend(head_out)");
        code.push("    return linear(x_attn, wo)\n");
    }
    if (hasMQA || nodeTypes.has('multi_query_attention')) {
        code.push("def multi_query_attention(x, wq, wk, wv, wo, keys, values, li, n_head=" + attnNHead + "):");
        code.push("    n_embd = len(x)");
        code.push("    head_dim = n_embd // n_head");
        code.push("    q = linear(x, wq)");
        code.push("    k = linear(x, wk)");
        code.push("    v = linear(x, wv)");
        code.push("    keys[li].append(k)");
        code.push("    values[li].append(v)");
        code.push("    x_attn = []");
        code.push("    for h in range(n_head):");
        code.push("        hs = h * head_dim");
        code.push("        q_h = q[hs:hs+head_dim]");
        code.push("        k_all = [ki[:head_dim] for ki in keys[li]]");
        code.push("        v_all = [vi[:head_dim] for vi in values[li]]");
        code.push("        attn_logits = [sum(q_h[j] * k_all[t][j] for j in range(head_dim)) / (head_dim ** 0.5) for t in range(len(k_all))]");
        code.push("        attn_weights = softmax(attn_logits)");
        code.push("        head_out = [sum(attn_weights[t] * v_all[t][j] for t in range(len(v_all))) for j in range(head_dim)]");
        code.push("        x_attn.extend(head_out)");
        code.push("    return linear(x_attn, wo)\n");
    }
    if (hasGQA || nodeTypes.has('grouped_query_attention')) {
        code.push("def grouped_query_attention(x, wq, wk, wv, wo, keys, values, li, n_head=" + attnNHead + ", n_kv_groups=" + attnNKvGroups + "):");
        code.push("    # Gercek GQA: Q tam boyutta (n_head), K/V kucuk boyutta (n_kv_groups head).");
        code.push("    # Her grup, grup_basina_head adet Q head'i tarafindan paylasilir.");
        code.push("    n_embd = len(x)");
        code.push("    head_dim = n_embd // n_head");
        code.push("    q = linear(x, wq)              # uzunluk n_embd (n_head * head_dim)");
        code.push("    k = linear(x, wk)              # uzunluk n_kv_groups * head_dim");
        code.push("    v = linear(x, wv)              # uzunluk n_kv_groups * head_dim");
        code.push("    keys[li].append(k)");
        code.push("    values[li].append(v)");
        code.push("    heads_per_group = n_head // n_kv_groups");
        code.push("    x_attn = []");
        code.push("    for h in range(n_head):");
        code.push("        g = h // heads_per_group       # bu head'in ait oldugu KV grubu");
        code.push("        q_h = q[h*head_dim:(h+1)*head_dim]");
        code.push("        k_h_all = [ki[g*head_dim:(g+1)*head_dim] for ki in keys[li]]");
        code.push("        v_h_all = [vi[g*head_dim:(g+1)*head_dim] for vi in values[li]]");
        code.push("        a_logits = [sum(q_h[j] * k_h_all[t][j] for j in range(head_dim)) / (head_dim ** 0.5) for t in range(len(k_h_all))]");
        code.push("        a_weights = softmax(a_logits)");
        code.push("        head_out = [sum(a_weights[t] * v_h_all[t][j] for t in range(len(v_h_all))) for j in range(head_dim)]");
        code.push("        x_attn.extend(head_out)");
        code.push("    return linear(x_attn, wo)\n");
    }
    code.push("# --- 3. TOKENIZER ---");
    if (tokenizerType === 'char') {
        code.push("class CharTokenizer:");
        code.push("    def __init__(self, docs):");
        code.push("        self.uchars = sorted(set(''.join(docs)))");
        code.push("        self.vocab = self.uchars");
        code.push("        self.BOS = len(self.uchars)");
        code.push("        self.vocab_size = len(self.uchars) + 1");
        code.push("    def encode(self, text):");
        code.push("        return [self.uchars.index(ch) for ch in text if ch in self.uchars]");
        code.push("    def decode(self, ids):");
        code.push("        return ''.join(self.uchars[i] for i in ids if i < len(self.uchars))\n");
    } else if (tokenizerType === 'bpe') {
        const mc = tokenizerParams.merge_count || 100;
        code.push("class BPETokenizer:");
        code.push("    def __init__(self, docs, merge_count=" + mc + "):");
        code.push("        all_text = ''.join(docs)");
        code.push("        self.uchars = sorted(set(all_text))");
        code.push("        self.vocab = list(self.uchars)");
        code.push("        self.merges = {}");
        code.push("        self._train(all_text, merge_count)");
        code.push("        self.BOS = len(self.vocab)");
        code.push("        self.vocab_size = len(self.vocab) + 1");
        code.push("    def _get_pairs(self, tokens):");
        code.push("        counts = {}");
        code.push("        for i in range(len(tokens) - 1):");
        code.push("            pair = (tokens[i], tokens[i+1])");
        code.push("            counts[pair] = counts.get(pair, 0) + 1");
        code.push("        return counts");
        code.push("    def _train(self, text, num_merges):");
        code.push("        tokens = list(text)");
        code.push("        for i in range(num_merges):");
        code.push("            pairs = self._get_pairs(tokens)");
        code.push("            if not pairs: break");
        code.push("            best = max(pairs, key=pairs.get)");
        code.push("            new_token = best[0] + best[1]");
        code.push("            self.merges[best] = new_token");
        code.push("            if new_token not in self.vocab: self.vocab.append(new_token)");
        code.push("            new_tokens, j = [], 0");
        code.push("            while j < len(tokens):");
        code.push("                if j < len(tokens) - 1 and (tokens[j], tokens[j+1]) == best: new_tokens.append(new_token); j += 2");
        code.push("                else: new_tokens.append(tokens[j]); j += 1");
        code.push("            tokens = new_tokens");
        code.push("    def encode(self, text):");
        code.push("        tokens = list(text)");
        code.push("        while len(tokens) >= 2:");
        code.push("            pairs = {}");
        code.push("            for i in range(len(tokens) - 1):");
        code.push("                pair = (tokens[i], tokens[i+1])");
        code.push("                if pair in self.merges: pairs[pair] = pairs.get(pair, 0) + 1");
        code.push("            if not pairs: break");
        code.push("            merge_order = list(self.merges.keys())");
        code.push("            best = min(pairs.keys(), key=lambda p: merge_order.index(p) if p in self.merges else float('inf'))");
        code.push("            new_tokens, i = [], 0");
        code.push("            while i < len(tokens):");
        code.push("                if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == best: new_tokens.append(self.merges[best]); i += 2");
        code.push("                else: new_tokens.append(tokens[i]); i += 1");
        code.push("            tokens = new_tokens");
        code.push("        result = []");
        code.push("        for t in tokens:");
        code.push("            if t in self.vocab: result.append(self.vocab.index(t))");
        code.push("        return result");
        code.push("    def decode(self, ids):");
        code.push("        return ''.join(self.vocab[i] for i in ids if i < len(self.vocab))\n");
    } else if (tokenizerType === 'wordpiece') {
        const mc = tokenizerParams.merge_count || 100;
        code.push("class WordPieceTokenizer:");
        code.push("    def __init__(self, docs, merge_count=" + mc + "):");
        code.push("        all_text = ''.join(docs)");
        code.push("        self.uchars = sorted(set(all_text))");
        code.push("        self.vocab = list(self.uchars)");
        code.push("        self.merges = {}");
        code.push("        self.word_boundaries = set()");
        code.push("        self._train(docs, merge_count)");
        code.push("        self.BOS = len(self.vocab)");
        code.push("        self.vocab_size = len(self.vocab) + 1");
        code.push("    def _train(self, docs, num_merges):");
        code.push("        words = []");
        code.push("        for doc in docs:");
        code.push("            for word in doc.split(): words.append(list(word))");
        code.push("        for i in range(num_merges):");
        code.push("            pair_counts = {}");
        code.push("            for word in words:");
        code.push("                for j in range(len(word) - 1):");
        code.push("                    pair = (word[j], word[j+1])");
        code.push("                    pair_counts[pair] = pair_counts.get(pair, 0) + 1");
        code.push("            if not pair_counts: break");
        code.push("            best = max(pair_counts, key=pair_counts.get)");
        code.push("            new_token = best[0] + best[1]");
        code.push("            self.merges[best] = new_token");
        code.push("            if new_token not in self.vocab: self.vocab.append(new_token)");
        code.push("            for word in words:");
        code.push("                new_word, j = [], 0");
        code.push("                while j < len(word):");
        code.push("                    if j < len(word) - 1 and (word[j], word[j+1]) == best: new_word.append(new_token); j += 2");
        code.push("                    else: new_word.append(word[j]); j += 1");
        code.push("                word[:] = new_word");
        code.push("    def encode(self, text):");
        code.push("        result = []");
        code.push("        for word in text.split():");
        code.push("            start_idx = len(result)");
        code.push("            tokens = list(word)");
        code.push("            changed = True");
        code.push("            while changed:");
        code.push("                changed = False");
        code.push("                new_tokens, i = [], 0");
        code.push("                while i < len(tokens):");
        code.push("                    if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) in self.merges: new_tokens.append(self.merges[(tokens[i], tokens[i+1])]); i += 2; changed = True");
        code.push("                    else: new_tokens.append(tokens[i]); i += 1");
        code.push("                tokens = new_tokens");
        code.push("            for t in tokens:");
        code.push("                if t in self.vocab: result.append(self.vocab.index(t))");
        code.push("            if result: self.word_boundaries.add(len(result) - 1)");
        code.push("        return result");
        code.push("    def decode(self, ids):");
        code.push("        parts, current = [], []");
        code.push("        for idx, i in enumerate(ids):");
        code.push("            token = self.vocab[i] if i < len(self.vocab) else '?'");
        code.push("            current.append(token)");
        code.push("            if idx in self.word_boundaries: parts.append(''.join(current)); current = []");
        code.push("        if current: parts.append(''.join(current))");
        code.push("        return ' '.join(parts)\n");
    } else if (tokenizerType === 'unigram') {
        const vs = tokenizerParams.vocab_size || 200;
        code.push("class UnigramTokenizer:");
        code.push("    def __init__(self, docs, target_vocab_size=" + vs + "):");
        code.push("        import math as _math");
        code.push("        all_text = ''.join(docs)");
        code.push("        self.uchars = sorted(set(all_text))");
        code.push("        self.vocab = list(self.uchars)");
        code.push("        self.scores = {ch: -1.0 for ch in self.uchars}");
        code.push("        pair_counts = {}");
        code.push("        for i in range(len(all_text) - 1):");
        code.push("            pair = all_text[i] + all_text[i+1]");
        code.push("            pair_counts[pair] = pair_counts.get(pair, 0) + 1");
        code.push("        for pair, cnt in sorted(pair_counts.items(), key=lambda x: -x[1]):");
        code.push("            if len(self.vocab) >= target_vocab_size: break");
        code.push("            if pair not in self.vocab:");
        code.push("                self.vocab.append(pair)");
        code.push("                self.scores[pair] = -_math.log(cnt / len(all_text))");
        code.push("        self.BOS = len(self.vocab)");
        code.push("        self.vocab_size = len(self.vocab) + 1");
        code.push("    def encode(self, text):");
        code.push("        result, i = [], 0");
        code.push("        while i < len(text):");
        code.push("            best_len, best_id = 1, -1");
        code.push("            for l in range(min(8, len(text) - i), 0, -1):");
        code.push("                sub = text[i:i+l]");
        code.push("                if sub in self.vocab: best_len = l; best_id = self.vocab.index(sub); break");
        code.push("            if best_id >= 0: result.append(best_id)");
        code.push("            i += best_len");
        code.push("        return result");
        code.push("    def decode(self, ids):");
        code.push("        return ''.join(self.vocab[i] if i < len(self.vocab) else '?' for i in ids)\n");
    } else if (tokenizerType === 'sentencepiece') {
        const vs = tokenizerParams.vocab_size || 200;
        const mc = tokenizerParams.merge_count || 50;
        code.push("class SentencePieceTokenizer:");
        code.push("    def __init__(self, docs, vocab_size=" + vs + ", merge_count=" + mc + "):");
        code.push("        import math as _math");
        code.push("        all_text = ''.join(docs)");
        code.push("        self.uchars = sorted(set(all_text))");
        code.push("        self.vocab = list(self.uchars)");
        code.push("        self.scores = {ch: -1.0 for ch in self.uchars}");
        code.push("        pair_counts = {}");
        code.push("        for i in range(len(all_text) - 1):");
        code.push("            pair = all_text[i] + all_text[i+1]");
        code.push("            pair_counts[pair] = pair_counts.get(pair, 0) + 1");
        code.push("        for pair, cnt in sorted(pair_counts.items(), key=lambda x: -x[1]):");
        code.push("            if len(self.vocab) >= vocab_size: break");
        code.push("            if pair not in self.vocab:");
        code.push("                self.vocab.append(pair)");
        code.push("                self.scores[pair] = -_math.log(cnt / len(all_text))");
        code.push("        tokens = list(all_text)");
        code.push("        for _ in range(merge_count):");
        code.push("            pairs = {}");
        code.push("            for i in range(len(tokens) - 1):");
        code.push("                p = tokens[i] + tokens[i+1]");
        code.push("                pairs[p] = pairs.get(p, 0) + 1");
        code.push("            if not pairs: break");
        code.push("            best = max(pairs, key=pairs.get)");
        code.push("            new_tokens, j = [], 0");
        code.push("            while j < len(tokens):");
        code.push("                if j < len(tokens) - 1 and tokens[j] + tokens[j+1] == best: new_tokens.append(best); j += 2");
        code.push("                else: new_tokens.append(tokens[j]); j += 1");
        code.push("            tokens = new_tokens");
        code.push("            if best not in self.vocab: self.vocab.append(best)");
        code.push("        self.BOS = len(self.vocab)");
        code.push("        self.vocab_size = len(self.vocab) + 1");
        code.push("    def encode(self, text):");
        code.push("        result, i = [], 0");
        code.push("        while i < len(text):");
        code.push("            best_len, best_id = 1, -1");
        code.push("            for l in range(min(12, len(text) - i), 0, -1):");
        code.push("                sub = text[i:i+l]");
        code.push("                if sub in self.vocab: best_len = l; best_id = self.vocab.index(sub); break");
        code.push("            if best_id >= 0: result.append(best_id)");
        code.push("            i += best_len");
        code.push("        return result");
        code.push("    def decode(self, ids):");
        code.push("        return ''.join(self.vocab[i] if i < len(self.vocab) else '?' for i in ids)\n");
    } else if (tokenizerType === 'tiktoken') {
        const mc = tokenizerParams.merge_count || 100;
        code.push("class TiktokenTokenizer:");
        code.push("    def __init__(self, docs, merge_count=" + mc + "):");
        code.push("        all_text = ''.join(docs)");
        code.push("        self.uchars = sorted(set(all_text))");
        code.push("        self.vocab = list(self.uchars)");
        code.push("        self.merges = {}");
        code.push("        self.byte_merges = {}");
        code.push("        self._train(all_text, merge_count)");
        code.push("        self.BOS = len(self.vocab)");
        code.push("        self.vocab_size = len(self.vocab) + 1");
        code.push("    def _train(self, text, num_merges):");
        code.push("        tokens = list(text.encode('utf-8'))");
        code.push("        for i in range(num_merges):");
        code.push("            pairs = {}");
        code.push("            for j in range(len(tokens) - 1):");
        code.push("                p = (tokens[j], tokens[j+1])");
        code.push("                pairs[p] = pairs.get(p, 0) + 1");
        code.push("            if not pairs: break");
        code.push("            best = max(pairs, key=pairs.get)");
        code.push("            new_token = best[0] + best[1]");
        code.push("            self.byte_merges[best] = new_token");
        code.push("            new_tokens, j = [], 0");
        code.push("            while j < len(tokens):");
        code.push("                if j < len(tokens) - 1 and (tokens[j], tokens[j+1]) == best: new_tokens.append(new_token); j += 2");
        code.push("                else: new_tokens.append(tokens[j]); j += 1");
        code.push("            tokens = new_tokens");
        code.push("        for t in tokens:");
        code.push("            if t not in self.vocab: self.vocab.append(t)");
        code.push("    def encode(self, text):");
        code.push("        tokens = list(text.encode('utf-8'))");
        code.push("        for t in tokens:");
        code.push("            if isinstance(t, int) and t not in self.vocab: self.vocab.append(t)");
        code.push("        while len(tokens) >= 2:");
        code.push("            pairs = {}");
        code.push("            for i in range(len(tokens) - 1):");
        code.push("                p = (tokens[i], tokens[i+1])");
        code.push("                if p in self.byte_merges: pairs[p] = pairs.get(p, 0) + 1");
        code.push("            if not pairs: break");
        code.push("            merge_order = list(self.byte_merges.keys())");
        code.push("            best = min(pairs.keys(), key=lambda p: merge_order.index(p) if p in self.byte_merges else float('inf'))");
        code.push("            new_tokens, i = [], 0");
        code.push("            while i < len(tokens):");
        code.push("                if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == best: new_tokens.append(self.byte_merges[best]); i += 2");
        code.push("                else: new_tokens.append(tokens[i]); i += 1");
        code.push("            tokens = new_tokens");
        code.push("        result = []");
        code.push("        for t in tokens:");
        code.push("            if t in self.vocab: result.append(self.vocab.index(t))");
        code.push("        return result");
        code.push("    def decode(self, ids):");
        code.push("        byte_list = []");
        code.push("        for i in ids:");
        code.push("            t = self.vocab[i] if i < len(self.vocab) else 32");
        code.push("            if isinstance(t, int): byte_list.append(t)");
        code.push("            elif isinstance(t, bytes): byte_list.extend(t)");
        code.push("            elif isinstance(t, str): byte_list.extend(t.encode('utf-8'))");
        code.push("        return bytes(byte_list).decode('utf-8', errors='replace')\n");
    } else if (tokenizerType === 'word') {
        code.push("class WordTokenizer:");
        code.push("    def __init__(self, docs):");
        code.push("        all_words = []");
        code.push("        for doc in docs: all_words.extend(doc.lower().split())");
        code.push("        self.vocab = sorted(set(all_words))");
        code.push("        self.BOS = len(self.vocab)");
        code.push("        self.vocab_size = len(self.vocab) + 1");
        code.push("    def encode(self, text):");
        code.push("        tokens = text.lower().split()");
        code.push("        return [self.vocab.index(w) for w in tokens if w in self.vocab]");
        code.push("    def decode(self, ids):");
        code.push("        return ' '.join(self.vocab[i] if i < len(self.vocab) else '?' for i in ids)\n");
    } else if (tokenizerType === 'minhash') {
        const ng = tokenizerParams.n_gram || 3;
        const ns = tokenizerParams.n_sigs || 8;
        code.push("class MinHashTokenizer:");
        code.push("    def __init__(self, docs, n_gram=" + ng + ", n_sigs=" + ns + "):");
        code.push("        self.n_gram = n_gram");
        code.push("        self.n_sigs = n_sigs");
        code.push("        all_ngrams = set()");
        code.push("        for doc in docs:");
        code.push("            for i in range(len(doc) - n_gram + 1): all_ngrams.add(doc[i:i+n_gram])");
        code.push("        self.ngram_list = sorted(all_ngrams)");
        code.push("        self.BOS = n_sigs");
        code.push("        self.vocab_size = n_sigs + 1");
        code.push("    def encode(self, text):");
        code.push("        sigs = [0] * self.n_sigs");
        code.push("        for i in range(len(text) - self.n_gram + 1):");
        code.push("            ng = text[i:i+self.n_gram]");
        code.push("            if ng in self.ngram_list:");
        code.push("                h = hash(ng)");
        code.push("                for k in range(self.n_sigs): sigs[k] = max(sigs[k], h ^ (k * 0x9E3779B97F4A7C15))");
        code.push("        return [abs(s) % self.vocab_size for s in sigs]");
        code.push("    def decode(self, ids):");
        code.push("        return '[minhash:' + '-'.join(str(i) for i in ids) + ']'\n");
    }
    const datasetFile = currentDataset || 'names.txt';
    code.push("# --- 4. VERI SETI ---");
    code.push("DATASET_FILE = os.environ.get('LLM_DATASET', '" + datasetFile + "')");
    code.push("DATASET_PATH = os.path.join('datasets', DATASET_FILE) if os.path.exists(os.path.join('datasets', DATASET_FILE)) else DATASET_FILE");
    code.push("if not os.path.exists(DATASET_PATH):");
    code.push("    with open(DATASET_PATH, 'w') as f: f.write('hello world\\ntest llm\\nai model\\npython code\\n')");
    code.push("docs = [line.strip() for line in open(DATASET_PATH) if line.strip()]");
    code.push("if not docs:");
    code.push("    docs = ['hello world', 'test llm', 'ai model']");
    code.push("    print('UYARI: Veri seti bos, varsayilan ornek kullaniliyor')");
    if (tokenizerType === 'char') code.push("tok = CharTokenizer(docs)");
    else if (tokenizerType === 'bpe') code.push("tok = BPETokenizer(docs, merge_count=" + (tokenizerParams.merge_count || 100) + ")");
    else if (tokenizerType === 'wordpiece') code.push("tok = WordPieceTokenizer(docs, merge_count=" + (tokenizerParams.merge_count || 100) + ")");
    else if (tokenizerType === 'unigram') code.push("tok = UnigramTokenizer(docs, target_vocab_size=" + (tokenizerParams.vocab_size || 200) + ")");
    else if (tokenizerType === 'sentencepiece') code.push("tok = SentencePieceTokenizer(docs, vocab_size=" + (tokenizerParams.vocab_size || 200) + ", merge_count=" + (tokenizerParams.merge_count || 50) + ")");
    else if (tokenizerType === 'tiktoken') code.push("tok = TiktokenTokenizer(docs, merge_count=" + (tokenizerParams.merge_count || 100) + ")");
    else if (tokenizerType === 'word') code.push("tok = WordTokenizer(docs)");
    else if (tokenizerType === 'minhash') code.push("tok = MinHashTokenizer(docs, n_gram=" + (tokenizerParams.n_gram || 3) + ", n_sigs=" + (tokenizerParams.n_sigs || 8) + ")");
    code.push("vocab_size = tok.vocab_size");
    code.push("BOS = tok.BOS\n");
    code.push("# --- 5. MODEL PARAMETRELERI ---");
    code.push("n_embd = " + cfg.n_embd);
    code.push("block_size = " + cfg.block_size);
    code.push("n_layer = " + nLayer);
    code.push("matrix = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]");
    const normFn = blockConfig ? blockConfig.norm_type : (nodeTypes.has('rmsnorm') ? 'rmsnorm' : nodeTypes.has('layernorm') ? 'layernorm' : 'rmsnorm');
    const mlpFn = blockConfig ? blockConfig.mlp_type : (nodeTypes.has('swiglu') ? 'swiglu' : nodeTypes.has('gelu') ? 'gelu' : 'relu');
    const attnFn = blockConfig ? blockConfig.attn_type : (nodeTypes.has('grouped_query_attention') ? 'grouped_query_attention' : 'attention');
    const isGQALayer = (attnFn === 'grouped_query_attention');
    const isMQALayer = (attnFn === 'multi_query_attention');
    if (nLayer > 1 || hasTransformerBlock) {
        code.push("n_head = " + attnNHead);
        code.push("n_kv_groups = " + attnNKvGroups);
        code.push("head_dim = n_embd // n_head");
        code.push("def make_layer():");
        code.push("    layer = {}");
        code.push("    layer['attn_wq'] = matrix(n_embd, n_embd)");
        if (isGQALayer) {
            code.push("    layer['attn_wk'] = matrix(n_kv_groups * head_dim, n_embd)  # GQA: kucuk K");
            code.push("    layer['attn_wv'] = matrix(n_kv_groups * head_dim, n_embd)  # GQA: kucuk V");
        } else if (isMQALayer) {
            code.push("    layer['attn_wk'] = matrix(head_dim, n_embd)  # MQA: tek K head");
            code.push("    layer['attn_wv'] = matrix(head_dim, n_embd)  # MQA: tek V head");
        } else {
            code.push("    layer['attn_wk'] = matrix(n_embd, n_embd)");
            code.push("    layer['attn_wv'] = matrix(n_embd, n_embd)");
        }
        code.push("    layer['attn_wo'] = matrix(n_embd, n_embd)");
        if (mlpFn === 'swiglu' || nodeTypes.has('swiglu')) {
            code.push("    layer['mlp_wg'] = matrix(4 * n_embd, n_embd)");
            code.push("    layer['mlp_wu'] = matrix(4 * n_embd, n_embd)");
            code.push("    layer['mlp_wd'] = matrix(n_embd, 4 * n_embd)");
        }
        if (mlpFn === 'glu' || nodeTypes.has('glu')) {
            code.push("    layer['mlp_wg'] = matrix(4 * n_embd, n_embd)");
            code.push("    layer['mlp_wu'] = matrix(4 * n_embd, n_embd)");
            code.push("    layer['mlp_wd'] = matrix(n_embd, 4 * n_embd)");
        }
        if (mlpFn === 'geglu' || nodeTypes.has('geglu')) {
            code.push("    layer['mlp_wg'] = matrix(4 * n_embd, n_embd)");
            code.push("    layer['mlp_wu'] = matrix(4 * n_embd, n_embd)");
            code.push("    layer['mlp_wd'] = matrix(n_embd, 4 * n_embd)");
        }
        if (mlpFn === 'relu' || nodeTypes.has('relu')) {
            code.push("    layer['mlp_w1'] = matrix(4 * n_embd, n_embd)");
            code.push("    layer['mlp_w2'] = matrix(n_embd, 4 * n_embd)");
        }
        if (mlpFn === 'gelu' || nodeTypes.has('gelu')) {
            code.push("    layer['gelu_w1'] = matrix(4 * n_embd, n_embd)");
            code.push("    layer['gelu_w2'] = matrix(n_embd, 4 * n_embd)");
        }
        code.push("    return layer\n");
        code.push("state_dict = {");
        code.push("    'wte': matrix(vocab_size, n_embd),");
        code.push("    'wpe': matrix(block_size, n_embd),");
        code.push("    'layers': [make_layer() for _ in range(n_layer)],");
        code.push("    'lm_head': matrix(vocab_size, n_embd)");
        code.push("}");
        code.push("params = [p for mat in [state_dict['wte'], state_dict['wpe'], state_dict['lm_head']] for row in mat for p in row]");
        code.push("for layer in state_dict['layers']:");
        code.push("    params.extend(p for mat in layer.values() for row in mat for p in row)");
    } else {
        const isMQALayer = (attnFn === 'multi_query_attention');
        if (hasAttn) {
            code.push("n_head = " + attnNHead);
            code.push("n_kv_groups = " + attnNKvGroups);
            code.push("head_dim = n_embd // n_head");
        }
        code.push("state_dict = {");
        code.push("    'wte': matrix(vocab_size, n_embd),");
        code.push("    'wpe': matrix(block_size, n_embd),");
        if (hasAttn) {
            code.push("    'attn_wq': matrix(n_embd, n_embd),");
            if (isGQALayer) {
                code.push("    'attn_wk': matrix(n_kv_groups * head_dim, n_embd),  # GQA: kucuk K");
                code.push("    'attn_wv': matrix(n_kv_groups * head_dim, n_embd),  # GQA: kucuk V");
            } else if (isMQALayer) {
                code.push("    'attn_wk': matrix(head_dim, n_embd),  # MQA: tek K head");
                code.push("    'attn_wv': matrix(head_dim, n_embd),  # MQA: tek V head");
            } else {
                code.push("    'attn_wk': matrix(n_embd, n_embd),");
                code.push("    'attn_wv': matrix(n_embd, n_embd),");
            }
            code.push("    'attn_wo': matrix(n_embd, n_embd),");
        }
        if (nodeTypes.has('swiglu')) { code.push("    'mlp_wg': matrix(4 * n_embd, n_embd),"); code.push("    'mlp_wu': matrix(4 * n_embd, n_embd),"); code.push("    'mlp_wd': matrix(n_embd, 4 * n_embd),"); }
        if (nodeTypes.has('glu')) { code.push("    'mlp_wg': matrix(4 * n_embd, n_embd),"); code.push("    'mlp_wu': matrix(4 * n_embd, n_embd),"); code.push("    'mlp_wd': matrix(n_embd, 4 * n_embd),"); }
        if (nodeTypes.has('geglu')) { code.push("    'mlp_wg': matrix(4 * n_embd, n_embd),"); code.push("    'mlp_wu': matrix(4 * n_embd, n_embd),"); code.push("    'mlp_wd': matrix(n_embd, 4 * n_embd),"); }
        if (nodeTypes.has('relu')) { code.push("    'mlp_w1': matrix(4 * n_embd, n_embd),"); code.push("    'mlp_w2': matrix(n_embd, 4 * n_embd),"); }
        if (nodeTypes.has('gelu')) { code.push("    'gelu_w1': matrix(4 * n_embd, n_embd),"); code.push("    'gelu_w2': matrix(n_embd, 4 * n_embd),"); }
        code.push("    'lm_head': matrix(vocab_size, n_embd)");
        code.push("}");
        code.push("params = [p for mat in state_dict.values() for row in mat for p in row]");
    }
    code.push("print(f'Vocab: {vocab_size}, Katman: {n_layer}, Parametre: {len(params)}')\n");
    if (hasAttn) {
        code.push("keys = {i: [] for i in range(n_layer)}");
        code.push("values = {i: [] for i in range(n_layer)}");
        code.push("def clear_cache():");
        code.push("    for i in range(n_layer): keys[i] = []; values[i] = []\n");
    }
    code.push("# --- 6. FORWARD PASS ---");
    code.push("def forward(token_id, pos_id):");
    code.push("    x = [t + p for t, p in zip(state_dict['wte'][token_id], state_dict['wpe'][pos_id])]");
    if (hasTransformerBlock || nLayer > 1) {
        code.push("    for li in range(n_layer):");
        code.push("        layer = state_dict['layers'][li]");
        code.push("        x_res = x");
        const normCall = normFn === 'rmsnorm' ? 'rmsnorm' : normFn === 'batchnorm' ? 'batchnorm' : 'layernorm';
        code.push("        x = " + normCall + "(x)");
        if (attnFn === 'grouped_query_attention') {
            code.push("        x = grouped_query_attention(x, layer['attn_wq'], layer['attn_wk'], layer['attn_wv'], layer['attn_wo'], keys, values, li)");
        } else if (attnFn === 'multi_query_attention') {
            code.push("        x = multi_query_attention(x, layer['attn_wq'], layer['attn_wk'], layer['attn_wv'], layer['attn_wo'], keys, values, li)");
        } else {
            code.push("        x = multi_head_attention(x, layer['attn_wq'], layer['attn_wk'], layer['attn_wv'], layer['attn_wo'], keys, values, li)");
        }
        code.push("        x = [a + b for a, b in zip(x, x_res)]");
        code.push("        x_res = x");
        code.push("        x = " + normCall + "(x)");
        if (mlpFn === 'swiglu') code.push("        x = swiglu_mlp(x, layer['mlp_wg'], layer['mlp_wu'], layer['mlp_wd'])");
        else if (mlpFn === 'glu') code.push("        x = glu_mlp(x, layer['mlp_wg'], layer['mlp_wu'], layer['mlp_wd'])");
        else if (mlpFn === 'geglu') code.push("        x = geglu_mlp(x, layer['mlp_wg'], layer['mlp_wu'], layer['mlp_wd'])");
        else if (mlpFn === 'relu') code.push("        x = relu_mlp(x, layer['mlp_w1'], layer['mlp_w2'])");
        else if (mlpFn === 'gelu') code.push("        x = gelu_mlp(x, layer['gelu_w1'], layer['gelu_w2'])");
        code.push("        x = [a + b for a, b in zip(x, x_res)]");
    } else {
        let varName = 'x';
        const varMap = {}; // nodeId -> o node'un cikti degisken adi
        for (let i = 0; i < chainNodes.length; i++) {
            const node = chainNodes[i];
            const t = node.name;
            const nextVar = `x${i}`;
            if (t === 'embedding') { code.push(`    ${nextVar} = ${varName}`); }
            else if (t === 'rmsnorm') { code.push(`    ${nextVar} = rmsnorm(${varName})`); }
            else if (t === 'layernorm') { code.push(`    ${nextVar} = layernorm(${varName})`); }
            else if (t === 'attention') { code.push(`    ${nextVar} = multi_head_attention(${varName}, state_dict['attn_wq'], state_dict['attn_wk'], state_dict['attn_wv'], state_dict['attn_wo'], keys, values, 0)`); }
            else if (t === 'grouped_query_attention') { code.push(`    ${nextVar} = grouped_query_attention(${varName}, state_dict['attn_wq'], state_dict['attn_wk'], state_dict['attn_wv'], state_dict['attn_wo'], keys, values, 0)`); }
            else if (t === 'swiglu') { code.push(`    ${nextVar} = swiglu_mlp(${varName}, state_dict['mlp_wg'], state_dict['mlp_wu'], state_dict['mlp_wd'])`); }
            else if (t === 'glu') { code.push(`    ${nextVar} = glu_mlp(${varName}, state_dict['mlp_wg'], state_dict['mlp_wu'], state_dict['mlp_wd'])`); }
            else if (t === 'geglu') { code.push(`    ${nextVar} = geglu_mlp(${varName}, state_dict['mlp_wg'], state_dict['mlp_wu'], state_dict['mlp_wd'])`); }
            else if (t === 'relu') { code.push(`    ${nextVar} = relu_mlp(${varName}, state_dict['mlp_w1'], state_dict['mlp_w2'])`); }
            else if (t === 'gelu') { code.push(`    ${nextVar} = gelu_mlp(${varName}, state_dict['gelu_w1'], state_dict['gelu_w2'])`); }
            else if (t === 'linear' || t === 'output') { code.push(`    ${nextVar} = linear(${varName}, state_dict['lm_head'])`); }
            else if (t === 'multi_query_attention') { code.push(`    ${nextVar} = multi_query_attention(${varName}, state_dict['attn_wq'], state_dict['attn_wk'], state_dict['attn_wv'], state_dict['attn_wo'], keys, values, 0)`); }
            else if (t === 'batchnorm') { code.push(`    ${nextVar} = batchnorm(${varName})`); }
            else if (t === 'rope') { code.push(`    # RoPE: Q ve K'ya rotasyon eklenir (dikkat oncesi)`); code.push(`    ${nextVar} = ${varName}`); }
            else if (t === 'alibi' || t === 'relative_position_bias') { code.push(`    # ${t}: pozisyon bias'i (dikkat icinde uygulanir)`); code.push(`    ${nextVar} = ${varName}`); }
            else if (t === 'parallel_residual') { code.push(`    # ParallelResidual: x + attn_norm + mlp_norm`); code.push(`    ${nextVar} = ${varName}`); }
            else if (t === 'residual_add') {
                // input_1 = ana yol (onceki node), input_2 = skip baglantisi
                let mainVar = varName;
                let skipVar = varName;
                if (node.inputConns && node.inputConns['input_1'] && node.inputConns['input_1'].length > 0) {
                    const mainNodeId = node.inputConns['input_1'][0].nodeId;
                    if (varMap[mainNodeId]) mainVar = varMap[mainNodeId];
                }
                if (node.inputConns && node.inputConns['input_2'] && node.inputConns['input_2'].length > 0) {
                    const skipNodeId = node.inputConns['input_2'][0].nodeId;
                    if (varMap[skipNodeId]) skipVar = varMap[skipNodeId];
                }
                code.push(`    ${nextVar} = [a + b for a, b in zip(${mainVar}, ${skipVar})]`);
            } else { code.push(`    ${nextVar} = ${varName}`); }
            varMap[String(node.id)] = nextVar; // bu node'un ciktisini kaydet
            varName = nextVar;
        }
    }
    code.push("    logits = linear(x, state_dict['lm_head'])");
    code.push("    return logits\n");
    code.push("# --- 7. EGITIM ---");
    code.push("m, v_opt = [0.0]*len(params), [0.0]*len(params)");
    code.push("print('\\n--- Egitim Basliyor ---')");
    code.push("loss_history = []");
    code.push("for step in range(" + cfg.train_steps + "):");
    code.push("    doc = docs[step % len(docs)]");
    code.push("    tokens = [BOS] + tok.encode(doc) + [BOS]");
    code.push("    if len(tokens) < 2: continue");
    if (hasAttn) code.push("    clear_cache()");
    code.push("    losses = []");
    code.push("    for pos_id in range(min(block_size, len(tokens)-1)):");
    code.push("        token_id = tokens[pos_id] if tokens[pos_id] < vocab_size else 0");
    code.push("        logits = forward(token_id, pos_id)");
    code.push("        probs = softmax(logits)");
    code.push("        target = tokens[pos_id+1] if tokens[pos_id+1] < len(probs) else 0");
    code.push("        loss_t = -probs[target].log()");
    code.push("        losses.append(loss_t)");
    code.push("    if not losses: continue");
    code.push("    loss = sum(losses) / len(losses)");
    code.push("    loss.backward()");
    code.push("    lr = " + cfg.learning_rate + " * (1 - step/" + cfg.train_steps + ")");
    code.push("    for i, p in enumerate(params):");
    code.push("        m[i] = 0.9 * m[i] + 0.1 * p.grad");
    code.push("        v_opt[i] = 0.99 * v_opt[i] + 0.01 * p.grad**2");
    code.push("        p.data -= lr * (m[i] / (v_opt[i]**0.5 + 1e-8))");
    code.push("        p.grad = 0");
    code.push("    loss_history.append(loss.data)");
    code.push("    print(f'Adim {step+1:2d} | Loss: {loss.data:.4f}')\n");
    code.push("# --- 8. CIKARIM ---");
    code.push("print('\\n--- Uretilen Metin ---')");
    if (hasAttn) code.push("clear_cache()");
    code.push("token_id = BOS");
    code.push("sample = []");
    code.push("_vocab_len = len(tok.vocab) if hasattr(tok, 'vocab') else len(tok.uchars)");
    code.push("for pos_id in range(min(15, block_size)):");
    code.push("    logits = forward(token_id if token_id < vocab_size else 0, pos_id)");
    code.push("    probs = softmax([l * 2.0 for l in logits])");
    code.push("    token_id = random.choices(range(len(probs)), weights=[p.data for p in probs])[0]");
    code.push("    if token_id == BOS: break");
    code.push("    if token_id < _vocab_len: sample.append(token_id)");
    code.push("print('Sonuc:', tok.decode(sample))");
    code.push("print(f'\\nLoss Gecmisi: {loss_history}')");
    const allNodes = Object.values(exportData.drawflow.Home.data);
    const connectedIds = new Set(dfNodes.map(n => String(n.id)));
    const orphanNodes = allNodes.filter(n => !connectedIds.has(String(n.id)));
    if (orphanNodes.length > 0) {
        code.push("\n# UYARI: Baglantisiz node'lar koda dahil edilmedi:");
        code.push("# " + orphanNodes.map(n => n.name.toUpperCase()).join(', '));
    }
    document.getElementById('code-output').textContent = code.join("\n");
    document.getElementById('code-panel').style.display = 'flex';
    document.getElementById('code-panel-title').textContent = 'Uretilen Python Kodu';
    if (window.hljs) { document.getElementById('code-output').removeAttribute('highlighted'); hljs.highlightElement(document.getElementById('code-output')); }
}

function generatePyTorchCode() {
    const exportData = editor.export();
    const dfNodes = traceConnectedChain(exportData);
    if (dfNodes.length === 0) { showToast('Once node ekleyin', 'warn'); return; }
    const cfg = getModelConfig();
    const nodeTypes = new Set(dfNodes.map(n => n.name));
    const hasTransformerBlock = nodeTypes.has('transformer_block');
    let blockConfig = null;
    if (hasTransformerBlock) {
        const blockNode = dfNodes.find(n => n.name === 'transformer_block');
        blockConfig = { norm_type: (blockNode.data && blockNode.data.norm_type) || 'rmsnorm', attn_type: (blockNode.data && blockNode.data.attn_type) || 'attention', mlp_type: (blockNode.data && blockNode.data.mlp_type) || 'swiglu', n_head: (blockNode.data && blockNode.data.n_head) || cfg.n_head, n_kv_groups: (blockNode.data && blockNode.data.n_kv_groups) || cfg.n_kv_groups };
    }
    const normType = blockConfig ? blockConfig.norm_type : (nodeTypes.has('rmsnorm') ? 'rmsnorm' : 'layernorm');
    const mlpType = blockConfig ? blockConfig.mlp_type : (nodeTypes.has('swiglu') ? 'swiglu' : nodeTypes.has('gelu') ? 'gelu' : 'relu');
    const nLayer = cfg.n_layer || 1;
    const nHead = blockConfig ? blockConfig.n_head : cfg.n_head;
    const NormClass = normType === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm';
    let code = [];
    code.push("import torch");
    code.push("import torch.nn as nn");
    code.push("import torch.nn.functional as F\n");
    if (normType === 'rmsnorm') {
        code.push("class RMSNorm(nn.Module):");
        code.push("    def __init__(self, dim, eps=1e-5):");
        code.push("        super().__init__()");
        code.push("        self.eps = eps");
        code.push("        self.weight = nn.Parameter(torch.ones(dim))");
        code.push("    def forward(self, x):");
        code.push("        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)");
        code.push("        return x * norm * self.weight\n");
    }
    code.push("class Attention(nn.Module):");
    code.push("    def __init__(self, n_embd, n_head):");
    code.push("        super().__init__()");
    code.push("        self.n_head = n_head");
    code.push("        self.head_dim = n_embd // n_head");
    code.push("        self.wq = nn.Linear(n_embd, n_embd)");
    code.push("        self.wk = nn.Linear(n_embd, n_embd)");
    code.push("        self.wv = nn.Linear(n_embd, n_embd)");
    code.push("        self.wo = nn.Linear(n_embd, n_embd)");
    code.push("    def forward(self, x, mask=None):");
    code.push("        B, T, C = x.shape");
    code.push("        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)");
    code.push("        k = self.wk(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)");
    code.push("        v = self.wv(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)");
    code.push("        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)");
    code.push("        if mask is not None: attn = attn.masked_fill(mask == 0, float('-inf'))");
    code.push("        attn = F.softmax(attn, dim=-1)");
    code.push("        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)");
    code.push("        return self.wo(out)\n");
    if (mlpType === 'swiglu') {
        code.push("class SwiGLUMLP(nn.Module):");
        code.push("    def __init__(self, n_embd, hidden_dim):");
        code.push("        super().__init__()");
        code.push("        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=False)");
        code.push("        self.w_up = nn.Linear(n_embd, hidden_dim, bias=False)");
        code.push("        self.w_down = nn.Linear(hidden_dim, n_embd, bias=False)");
        code.push("    def forward(self, x):");
        code.push("        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))\n");
    } else if (mlpType === 'gelu') {
        code.push("class GELUMLP(nn.Module):");
        code.push("    def __init__(self, n_embd, hidden_dim):");
        code.push("        super().__init__()");
        code.push("        self.w1 = nn.Linear(n_embd, hidden_dim, bias=False)");
        code.push("        self.w2 = nn.Linear(hidden_dim, n_embd, bias=False)");
        code.push("    def forward(self, x):");
        code.push("        return self.w2(F.gelu(self.w1(x)))\n");
    } else {
        code.push("class ReLUMLP(nn.Module):");
        code.push("    def __init__(self, n_embd, hidden_dim):");
        code.push("        super().__init__()");
        code.push("        self.w1 = nn.Linear(n_embd, hidden_dim, bias=False)");
        code.push("        self.w2 = nn.Linear(hidden_dim, n_embd, bias=False)");
        code.push("    def forward(self, x):");
        code.push("        return self.w2(F.relu(self.w1(x)))\n");
    }
    const MLPClass = mlpType === 'swiglu' ? 'SwiGLUMLP' : mlpType === 'gelu' ? 'GELUMLP' : 'ReLUMLP';
    code.push("class TransformerBlock(nn.Module):");
    code.push("    def __init__(self, n_embd, n_head):");
    code.push("        super().__init__()");
    code.push("        self.norm1 = " + NormClass + "(n_embd)");
    code.push("        self.attn = Attention(n_embd, n_head)");
    code.push("        self.norm2 = " + NormClass + "(n_embd)");
    code.push("        self.mlp = " + MLPClass + "(n_embd, 4 * n_embd)");
    code.push("    def forward(self, x, mask=None):");
    code.push("        x = x + self.attn(self.norm1(x), mask)");
    code.push("        x = x + self.mlp(self.norm2(x))");
    code.push("        return x\n");
    code.push("class LLMModel(nn.Module):");
    code.push("    def __init__(self, vocab_size, n_embd, block_size, n_layer, n_head):");
    code.push("        super().__init__()");
    code.push("        self.wte = nn.Embedding(vocab_size, n_embd)");
    code.push("        self.wpe = nn.Embedding(block_size, n_embd)");
    code.push("        self.blocks = nn.ModuleList([TransformerBlock(n_embd, n_head) for _ in range(n_layer)])");
    if (normType === 'rmsnorm') code.push("        self.norm_f = RMSNorm(n_embd)");
    else code.push("        self.norm_f = nn.LayerNorm(n_embd)");
    code.push("        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)");
    code.push("    def forward(self, idx):");
    code.push("        B, T = idx.shape");
    code.push("        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))");
    code.push("        mask = torch.tril(torch.ones(T, T, device=idx.device)).view(1, 1, T, T)");
    code.push("        for block in self.blocks: x = block(x, mask)");
    code.push("        x = self.norm_f(x)");
    code.push("        return self.lm_head(x)\n");
    code.push("# NOT: vocab_size'i kullandiginiz tokenizer'in gercek vocab boyutuna esitleyin.");
    code.push("# Pure-Python kod tokenizer'dan otomatik turetir; PyTorch'ta elle ayarlamalisiniz.");
    code.push(`model = LLMModel(vocab_size=${cfg.vocab_size}, n_embd=${cfg.n_embd}, block_size=${cfg.block_size}, n_layer=${nLayer}, n_head=${nHead})`);
    code.push("print(f'Parametre: {sum(p.numel() for p in model.parameters()):,}')");
    code.push("print(model)");
    document.getElementById('code-output').textContent = code.join("\n");
    document.getElementById('code-panel').style.display = 'flex';
    document.getElementById('code-panel-title').textContent = 'Uretilen PyTorch Kodu';
    if (window.hljs) { document.getElementById('code-output').removeAttribute('highlighted'); hljs.highlightElement(document.getElementById('code-output')); }
    showToast('PyTorch kodu uretildi!', 'success');
}

async function runInBrowser() {
    const code = document.getElementById('code-output').textContent;
    if (!code) { showToast("Once kod uretin", 'warn'); return; }
    document.getElementById('console-panel').style.display = 'flex';
    document.getElementById('loss-chart-panel').style.display = 'block';
    const consoleOutput = document.getElementById('console-output');
    consoleOutput.textContent = "Pyodide yukleniyor...\n";
    const btnRun = document.getElementById('btn-run');
    btnRun.disabled = true; btnRun.textContent = "Yukleniyor...";
    try {
        if (!window.pyodide) window.pyodide = await loadPyodide();
        consoleOutput.textContent += "Pyodide hazir. Calistiriliyor...\n---\n";
        await window.pyodide.runPythonAsync(`import sys, js\nclass JSOut:\n    def write(self, text):\n        if text.strip(): js.consoleOutputAppend(text)\n    def flush(self): pass\nclass JSError:\n    def write(self, text):\n        if text.strip(): js.consoleOutputAppend("HATA: " + text)\n    def flush(self): pass\nsys.stdout = JSOut()\nsys.stderr = JSError()\n`);
        await window.pyodide.runPythonAsync(code);
        consoleOutput.textContent += "\n---\nTamamlandi.";
    } catch (err) { consoleOutput.textContent += "\nHATA: " + err.message; }
    finally { btnRun.disabled = false; btnRun.textContent = "Tarayicida Calistir"; }
}

let currentServerPid = null;

async function runOnServer() {
    const code = document.getElementById('code-output').textContent;
    if (!code) { showToast("Once kod uretin", 'warn'); return; }
    document.getElementById('console-panel').style.display = 'flex';
    document.getElementById('loss-chart-panel').style.display = 'block';
    const consoleOutput = document.getElementById('console-output');
    const btnLocal = document.getElementById('btn-local');
    const btnStop = document.getElementById('btn-stop');
    consoleOutput.textContent = "Sunucuya baglaniyor...\n";
    btnLocal.disabled = true; btnLocal.textContent = "Calisiyor...";
    try {
        const resp = await fetch('http://localhost:5000/api/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ code, dataset: currentDataset || 'names.txt' }) });
        if (!resp.ok) throw new Error('Sunucuya baglanamadi');
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n'); buffer = lines.pop();
            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                try {
                    const msg = JSON.parse(line.slice(6));
                    if (msg.type === 'start') { currentServerPid = msg.pid; btnStop.style.display = 'inline-block'; consoleOutput.textContent += "PID: " + msg.pid + "\n---\n"; }
                    else if (msg.type === 'stdout') { consoleOutput.textContent += msg.data; consoleOutput.scrollTop = consoleOutput.scrollHeight; parseLossFromOutput(msg.data); }
                    else if (msg.type === 'exit') { consoleOutput.textContent += "\n---\nBitti (" + msg.code + ")"; }
                    else if (msg.type === 'error') { consoleOutput.textContent += "\nHATA: " + msg.data; }
                } catch (e) {}
            }
        }
    } catch (err) { consoleOutput.textContent += "\nHATA: " + err.message + "\npython3 python_core/server.py"; }
    finally { btnLocal.disabled = false; btnLocal.textContent = "Sunucuda Calistir"; btnStop.style.display = 'none'; currentServerPid = null; }
}

async function stopServer() {
    if (!currentServerPid) return;
    try { await fetch('http://localhost:5000/api/stop/' + currentServerPid, { method: 'POST' }); document.getElementById('console-output').textContent += "\nDurduruldu."; } catch (e) {}
    document.getElementById('btn-stop').style.display = 'none'; currentServerPid = null;
}

function parseLossFromOutput(text) {
    const match = text.match(/Adim\s+\d+\s*\|\s*Loss:\s*([\d.]+)/);
    if (match && window.lossChart) {
        const lossVal = parseFloat(match[1]);
        const chart = window.lossChart;
        chart.data.labels.push(String(chart.data.labels.length + 1));
        chart.data.datasets[0].data.push(lossVal);
        chart.update();
    }
}

function copyCode() {
    const code = document.getElementById('code-output').textContent;
    if (!code) return;
    navigator.clipboard.writeText(code).then(() => {
        const btn = document.getElementById('btn-copy');
        btn.textContent = "Kopyalandi!";
        setTimeout(() => { btn.textContent = "Kopyala"; }, 1500);
    });
}

window.consoleOutputAppend = function(text) {
    const consoleOutput = document.getElementById('console-output');
    consoleOutput.textContent += text;
    consoleOutput.scrollTop = consoleOutput.scrollHeight;
    parseLossFromOutput(text);
};
