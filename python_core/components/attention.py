COMPONENT_META = {
    "category": "attention",
    "category_label": "Dikkat Mekanizması",
    "components": [
        {
            "id": "attention",
            "label": "Multi-Head Attention",
            "description": "KV Cache destekli Multi-Head Attention. Autoregressive uretim icin keys/values birikir. Llama/GPT mimarisi.",
            "inputs": 1,
            "outputs": 1,
            "params": ["n_head"]
        },
        {
            "id": "grouped_query_attention",
            "label": "Grouped Query Attention",
            "description": "GQA: K ve V gruplara ayrilir, Q grup basina paylasilir. Llama-2/3 tarzi, daha verimli KV cache.",
            "inputs": 1,
            "outputs": 1,
            "params": ["n_head", "n_kv_groups"]
        },
        {
            "id": "multi_query_attention",
            "label": "Multi-Query Attention",
            "description": "MQA: Tum Q head'leri tek bir K/V head'ini paylasir. En verimli KV cache, en dusuk bellek.",
            "inputs": 1,
            "outputs": 1,
            "params": ["n_head"]
        },
        {
            "id": "multi_head_latent_attention",
            "label": "Multi-Head Latent Attention (MLA)",
            "description": "DeepSeek MLA: K ve V kucuk ortak bir latent vektorden uretilir; KV cache'te yalnizca latent saklanir.",
            "inputs": 1,
            "outputs": 1,
            "params": ["n_head", "mla_latent_dim"]
        }
    ]
}


def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]


def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


def multi_head_attention(x, wq, wk, wv, wo, keys, values, li, n_head=4):
    n_embd = len(x)
    head_dim = n_embd // n_head
    q = linear(x, wq)
    k = linear(x, wk)
    v = linear(x, wv)
    keys[li].append(k)
    values[li].append(v)
    x_attn = []
    for h in range(n_head):
        hs = h * head_dim
        q_h = q[hs:hs+head_dim]
        k_h_all = [ki[hs:hs+head_dim] for ki in keys[li]]
        v_h_all = [vi[hs:hs+head_dim] for vi in values[li]]
        attn_logits = [sum(q_h[j] * k_h_all[t][j] for j in range(head_dim)) / (head_dim ** 0.5) for t in range(len(k_h_all))]
        attn_weights = softmax(attn_logits)
        head_out = [sum(attn_weights[t] * v_h_all[t][j] for t in range(len(v_h_all))) for j in range(head_dim)]
        x_attn.extend(head_out)
    return linear(x_attn, wo)


def multi_query_attention(x, wq, wk, wv, wo, keys, values, li, n_head=4):
    n_embd = len(x)
    head_dim = n_embd // n_head
    q = linear(x, wq)
    k = linear(x, wk)
    v = linear(x, wv)
    keys[li].append(k)
    values[li].append(v)
    x_attn = []
    for h in range(n_head):
        hs = h * head_dim
        q_h = q[hs:hs+head_dim]
        k_all = [ki[:head_dim] for ki in keys[li]]
        v_all = [vi[:head_dim] for vi in values[li]]
        attn_logits = [sum(q_h[j] * k_all[t][j] for j in range(head_dim)) / (head_dim ** 0.5) for t in range(len(k_all))]
        attn_weights = softmax(attn_logits)
        head_out = [sum(attn_weights[t] * v_all[t][j] for t in range(len(v_all))) for j in range(head_dim)]
        x_attn.extend(head_out)
    return linear(x_attn, wo)


def bidirectional_attention(x_list, wq, wk, wv, wo, n_head=4):
    n_embd = len(x_list[0])
    head_dim = n_embd // n_head
    T = len(x_list)
    q = [linear(x, wq) for x in x_list]
    k = [linear(x, wk) for x in x_list]
    v = [linear(x, wv) for x in x_list]
    output = []
    for t in range(T):
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[t][hs:hs + head_dim]
            k_h = [k[s][hs:hs + head_dim] for s in range(T)]
            v_h = [v[s][hs:hs + head_dim] for s in range(T)]
            attn_logits = [sum(q_h[j] * k_h[s][j] for j in range(head_dim)) / (head_dim ** 0.5) for s in range(T)]
            attn_weights = softmax(attn_logits)
            head_out = [sum(attn_weights[s] * v_h[s][j] for s in range(T)) for j in range(head_dim)]
            x_attn.extend(head_out)
        output.append(linear(x_attn, wo))
    return output


def grouped_query_attention(x, wq, wk, wv, wo, keys, values, li, n_head=8, n_kv_groups=2):
    # Gercek GQA: Q tam boyutta (n_head), K/V kucuk boyutta (n_kv_groups head).
    # wk/wv matrisleri (n_kv_groups * head_dim, n_embd) seklinde olmalidir.
    n_embd = len(x)
    head_dim = n_embd // n_head
    q = linear(x, wq)
    k = linear(x, wk)
    v = linear(x, wv)
    keys[li].append(k)
    values[li].append(v)
    heads_per_group = n_head // n_kv_groups
    x_attn = []
    for h in range(n_head):
        g = h // heads_per_group
        q_h = q[h*head_dim:(h+1)*head_dim]
        k_h_all = [ki[g*head_dim:(g+1)*head_dim] for ki in keys[li]]
        v_h_all = [vi[g*head_dim:(g+1)*head_dim] for vi in values[li]]
        a_logits = [sum(q_h[j] * k_h_all[t][j] for j in range(head_dim)) / (head_dim ** 0.5) for t in range(len(k_h_all))]
        a_weights = softmax(a_logits)
        head_out = [sum(a_weights[t] * v_h_all[t][j] for t in range(len(v_h_all))) for j in range(head_dim)]
        x_attn.extend(head_out)
    return linear(x_attn, wo)
