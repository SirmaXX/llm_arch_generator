# LLM Mimari Oluşturucu (No-Code LLM Architecture Builder)

Sürükle-bırak ile dil modeli mimarisi tasarlayıp, çalıştırılabilir saf Python
(Karpathy micrograd tarzı) veya PyTorch kodu üreten no-code bir web uygulaması.

## Özellikler

- **Sürükle-bırak editör** (Drawflow): Tokenizer, Embedding, Transformer Block,
  Attention (MHA/GQA), Norm (RMSNorm/LayerNorm), MLP (SwiGLU/ReLU/GELU), Residual,
  LM Head node'ları.
- **4 Tokenizer**: Char, BPE, WordPiece, Unigram (encode/decode dahil üretilir).
- **Transformer Block**: Norm→Attn→+→Norm→MLP→+ kompozit bloğu, otomatik residual,
  `n_layer` ile tekrar, KV cache destekli autoregressive attention.
- **Hazır mimariler**: GPT-2, Modern SwiGLU, Llama-3 (GQA), BERT (WordPiece), Unigram.
- **Çift kod üretimi**: Saf Python (bağımlılıksız) ve PyTorch (`nn.Module`).
- **Çalıştırma**: Tarayıcıda (Pyodide) veya yerel Flask sunucuda (SSE ile canlı log).
- **Canlı loss grafiği** (Chart.js), **metin üretme** (inference) paneli.
- **Kaydet/Yükle** (localStorage + JSON dışa/içe aktarma), Undo/Redo.
- **Model istatistikleri**: parametre sayısı, boyut, FLOPs tahmini.
- **Mimari doğrulama**: eksik node, `n_embd % n_head`, GQA `n_head % n_kv_groups`.

## Kurulum

```bash
pip install -r requirements.txt
python3 python_core/server.py
# Tarayıcıda: http://localhost:5000
```

### Docker

```bash
docker build -t llm-arch .
docker run -p 5000:5000 llm-arch
```

## Proje Yapısı

```
python_core/
  server.py             Flask backend (statik servis + /api/run SSE + dataset API)
  autograd.py           micrograd Value sınıfı (referans)
  generate_manifest.py  components/*.py içindeki COMPONENT_META'dan
                        web_ui/js/components_registry.js üretir (sadece AST okur)
  components/*.py       Her node'un COMPONENT_META tanımı (+ referans runtime fn)
web_ui/
  index.html
  css/style.css
  js/
    components_registry.js  Node kataloğu (manifest'ten üretilir, elle de düzenlenebilir)
    components.js           Hazır mimari presetleri
    app.js                  Editör, sidebar, kaydet/yükle, doğrulama, inference UI
    codegen.js              Python + PyTorch kod üreticisi (asıl model mantığı burada)
datasets/                  names.txt, shakespeare.txt + kullanıcı yüklemeleri
tests/                     Otomatik testler (pytest)
```

> **Önemli**: Çalışan model mantığının tek kaynağı `web_ui/js/codegen.js`'tir.
> `python_core/components/*.py` içindeki runtime fonksiyonları yalnızca referanstır;
> uygulama bunları çalıştırmaz. `generate_manifest.py` sadece `COMPONENT_META`
> sözlüklerini okur (kod çalıştırmaz).

## Testler

```bash
python3 -m pytest tests/ -v
```

Testler tokenizer roundtrip'lerini ve üretilen Python kodunun her preset için
hatasız çalışıp loss'un düştüğünü doğrular (golden-file/smoke test).

## Güvenlik Uyarısı

`POST /api/run` gönderilen Python kodunu **sandbox olmadan** subprocess ile
çalıştırır. Bu uygulama **yalnızca yerel/güvenilir ortamda** kullanım içindir.
İnternete veya paylaşılan ağa açmadan önce kimlik doğrulama, sandbox (nsjail/
gVisor/konteyner izolasyonu), CORS allow-list, kaynak/zaman limitleri ve
non-root kullanıcı eklenmelidir.
