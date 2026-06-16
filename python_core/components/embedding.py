COMPONENT_META = {
    "category": "io",
    "category_label": "Girdi / Çıktı",
    "components": [
        {
            "id": "embedding",
            "label": "Token & Pozisyon Embedding",
            "description": "Kelime ve pozisyon bilgisini sayısal vektörlere (embedding) dönüştürür.",
            "inputs": 1,
            "outputs": 1,
            "params": []
        }
    ]
}

def embedding_lookup(token_id, pos_id, wte, wpe):
    tok_emb = wte[token_id]
    pos_emb = wpe[pos_id]
    return [t + p for t, p in zip(tok_emb, pos_emb)]
