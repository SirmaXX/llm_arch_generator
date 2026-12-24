COMPONENT_META = {
    "category": "connections",
    "category_label": "Bağlantı / Residual",
    "components": [
        {
            "id": "residual_add",
            "label": "Residual Add",
            "description": "Skip connection. Iki girisi toplar: x = a + b. Birinci girise attention/MLP cikisini, ikinciye ondan onceki vektoru baglayin.",
            "inputs": 2,
            "outputs": 1,
            "params": []
        }
    ]
}


def residual_add(x1, x2):
    return [a + b for a, b in zip(x1, x2)]
