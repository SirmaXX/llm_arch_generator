COMPONENT_META = {
    "category": "positional",
    "category_label": "Pozisyonel Kodlama",
    "components": [
        {
            "id": "rope",
            "label": "Rotary Position Embedding (RoPE)",
            "description": "Rotary Position Embedding: Llama, Mistral, Gemma'da kullanilan rotasyon bazli pozisyon kodlamasi. Q ve K vektorlerini dondurur.",
            "inputs": 1,
            "outputs": 1,
            "params": []
        },
        {
            "id": "ntk_rope",
            "label": "NTK-alpha RoPE",
            "description": "RoPE tabanini alpha ile buyutur; ayni model daha uzun baglama genellenir. Hunyuan / HY-MT.",
            "inputs": 1,
            "outputs": 1,
            "params": ["rope_alpha"]
        },
        {
            "id": "alibi",
            "label": "ALiBi Position Bias",
            "description": "Attention with Linear Biases: Uzaklikla dogrusal olarak artan bias ekler. Egitimdekinden uzun dizilere genellenir (BLOOM, MPT).",
            "inputs": 1,
            "outputs": 1,
            "params": []
        },
        {
            "id": "relative_position_bias",
            "label": "Relative Position Bias",
            "description": "T5 tarzi goreceli pozisyon bias'i. Query-Key arasindaki mesafeye gore ogrenilebilir bias ekler.",
            "inputs": 1,
            "outputs": 1,
            "params": []
        }
    ]
}


def rope_embed(q, k, pos_id, n_head, max_seq_len=128, theta=10000.0):
    import math
    head_dim = len(q) // n_head
    theta_vals = [theta ** (-2.0 * i / head_dim) for i in range(0, head_dim, 2)]
    cos_vals = [math.cos(pos_id * t) for t in theta_vals]
    sin_vals = [math.sin(pos_id * t) for t in theta_vals]
    q_out, k_out = [], []
    for h in range(n_head):
        hs = h * head_dim
        for i in range(0, head_dim, 2):
            idx = hs + i
            q1, q2 = q[idx], q[idx + 1] if idx + 1 < len(q) else q[idx]
            k1, k2 = k[idx], k[idx + 1] if idx + 1 < len(k) else k[idx]
            ci = i // 2
            q_out.append(q1 * cos_vals[ci] - q2 * sin_vals[ci])
            q_out.append(q1 * sin_vals[ci] + q2 * cos_vals[ci])
            k_out.append(k1 * cos_vals[ci] - k2 * sin_vals[ci])
            k_out.append(k1 * sin_vals[ci] + k2 * cos_vals[ci])
    return q_out, k_out


def alibi_bias(n_head, seq_len):
    slopes = []
    for i in range(1, n_head + 1):
        slopes.append(2 ** (-8.0 * i / n_head))
    bias = [[-slopes[h] * abs(i - j) for j in range(seq_len)] for i in range(seq_len)]
    return bias


def relative_position_bias(n_head, seq_len, num_buckets=32):
    bias = []
    for i in range(seq_len):
        row = []
        for j in range(seq_len):
            dist = abs(i - j)
            bucket = min(dist, num_buckets - 1)
            row.append(bucket)
        bias.append(row)
    return bias
