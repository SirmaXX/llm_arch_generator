COMPONENT_META = {
    "category": "io",
    "category_label": "Girdi / Çıktı",
    "components": [
        {
            "id": "output",
            "label": "LM Head (Çıkış)",
            "description": "Modelin nihai tahminlerini kelime dağarcığı (vocab) olasılıklarına (logits) dönüştürür.",
            "inputs": 1,
            "outputs": 0,
            "params": []
        }
    ]
}

def lm_head(x, w_head):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w_head]
