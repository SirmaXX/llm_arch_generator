COMPONENT_META = {
    "category": "mlp",
    "category_label": "Aktivasyon & MLP",
    "components": [
        {
            "id": "swiglu",
            "label": "SwiGLU MLP",
            "description": "SwiGLU: LLaMA ve modern modellerde kullanılan, Swish aktivasyonlu kapılı doğrusal birim (Gate + Up -> Swish * Up -> Down).",
            "inputs": 1,
            "outputs": 1,
            "params": []
        },
        {
            "id": "relu",
            "label": "ReLU MLP",
            "description": "ReLU (Rectified Linear Unit): Klasik ve hızlı aktivasyon fonksiyonu. Negatif değerleri sıfırlar.",
            "inputs": 1,
            "outputs": 1,
            "params": []
        },
        {
            "id": "gelu",
            "label": "GELU MLP",
            "description": "GELU (Gaussian Error Linear Unit): GPT-2 ve BERT'te kullanılan, düzgün aktivasyon fonksiyonu.",
            "inputs": 1,
            "outputs": 1,
            "params": []
        },
        {
            "id": "linear",
            "label": "Linear Katman",
            "description": "Doğrusal (Linear) dönüşüm katmanı. Basit matris çarpımı yapar, genellikle projeksiyon için kullanılır.",
            "inputs": 1,
            "outputs": 1,
            "params": []
        },
        {
            "id": "glu",
            "label": "GLU MLP",
            "description": "Gated Linear Unit: Sigmoid kapisi ile kontrol edilen dogrusal donusum. Dil modellemede etkili.",
            "inputs": 1,
            "outputs": 1,
            "params": []
        },
        {
            "id": "geglu",
            "label": "GEGLU MLP",
            "description": "GELU-Gated Linear Unit: GELU aktivasyonu ile kapili dogrusal birim. Gemma ve T5 v1.1'de kullanilir.",
            "inputs": 1,
            "outputs": 1,
            "params": []
        },
        {
            "id": "moe",
            "label": "Mixture of Experts (MoE)",
            "description": "Router her token icin birkac uzman (SwiGLU) secer; yalnizca onlar calisir. gpt-oss, DeepSeek, Qwen-MoE.",
            "inputs": 1,
            "outputs": 1,
            "params": ["n_experts", "n_active_experts", "n_shared_experts"]
        }
    ]
}

def relu_mlp(x, w1, w2):
    h = [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w1]
    h_act = [xi.relu() for xi in h]
    return [sum(wi * xi for wi, xi in zip(wo, h_act)) for wo in w2]

def swiglu_mlp(x, w_gate, w_up, w_down):
    h_gate = [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w_gate]
    h_up = [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w_up]
    h_act = []
    for i in range(len(h_gate)):
        swish = h_gate[i] * (1 + (-h_gate[i]).exp())**-1
        h_act.append(swish * h_up[i])
    return [sum(wi * xi for wi, xi in zip(wo, h_act)) for wo in w_down]

def glu_mlp(x, w_gate, w_up, w_down):
    h_gate = [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w_gate]
    h_up = [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w_up]
    h_act = []
    for i in range(len(h_gate)):
        gate = (1 + (-h_gate[i]).exp())**-1  # sigmoid
        h_act.append(gate * h_up[i])
    return [sum(wi * xi for wi, xi in zip(wo, h_act)) for wo in w_down]


def geglu_mlp(x, w_gate, w_up, w_down):
    h_gate = [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w_gate]
    h_up = [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w_up]
    h_act = []
    for xi in h_gate:
        inner = 0.7978845608028654 * (xi + 0.044715 * xi ** 3)
        e2z = (inner * 2).exp()
        tanh_val = (e2z - 1) / (e2z + 1)
        h_act.append(xi * 0.5 * (1 + tanh_val))
    h_act = [h_act[i] * h_up[i] for i in range(len(h_up))]
    return [sum(wi * xi for wi, xi in zip(wo, h_act)) for wo in w_down]


def gelu_mlp(x, w1, w2):
    h = [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w1]
    h_act = []
    for xi in h:
        # GELU tanh-approx: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
        inner = 0.7978845608028654 * (xi + 0.044715 * xi ** 3)
        e2z = (inner * 2).exp()
        tanh_val = (e2z - 1) / (e2z + 1)
        h_act.append(xi * 0.5 * (1 + tanh_val))
    return [sum(wi * xi for wi, xi in zip(wo, h_act)) for wo in w2]
