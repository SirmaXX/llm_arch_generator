COMPONENT_META = {
    "category": "normalization",
    "category_label": "Normalizasyon",
    "components": [
        {
            "id": "rmsnorm",
            "label": "RMSNorm",
            "description": "Kök Ortalama Kare (RMS) Normalizasyonu. Aktivasyonları stabilize eder, Llama ve modern modellerde tercih edilir.",
            "inputs": 1,
            "outputs": 1,
            "params": []
        },
        {
            "id": "layernorm",
            "label": "LayerNorm",
            "description": "Katman Normalizasyonu. Ortalama ve varyans bazlı normalizasyon, GPT-2 ve BERT'te kullanılır.",
            "inputs": 1,
            "outputs": 1,
            "params": []
        }
    ]
}

def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def layernorm(x):
    mean = sum(x) / len(x)
    var = sum((xi - mean) ** 2 for xi in x) / len(x)
    scale = (var + 1e-5) ** -0.5
    return [(xi - mean) * scale for xi in x]
