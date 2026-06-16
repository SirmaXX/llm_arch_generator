COMPONENT_META = {
    "category": "connections",
    "category_label": "Bağlantı / Residual",
    "components": [
        {
            "id": "residual_add",
            "label": "Residual Add",
            "description": "Skip connection. Iki girisi eleman bazli toplar: x = a + b. Transformer'da x_residual + x_attn icin kullanilir.",
            "inputs": 2,
            "outputs": 1,
            "params": []
        },
        {
            "id": "parallel_residual",
            "label": "Parallel Residual",
            "description": "PaLM tarzi paralel residual: Attn ve MLP paralel calisir, sonra toplanir. x + attn(norm(x)) + mlp(norm(x)).",
            "inputs": 1,
            "outputs": 1,
            "params": []
        }
    ]
}


def residual_add(x1, x2):
    return [a + b for a, b in zip(x1, x2)]

def parallel_residual(x, attn_out, mlp_out):
    return [a + b + c for a, b, c in zip(x, attn_out, mlp_out)]
