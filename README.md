# LLM Mimari Oluşturucu (No-Code LLM Architecture Builder)

LLM mimarisi çalışmak isteyen insanlar için sandbox
![ui](window.png)

## Özellikler

- **Sürükle-bırak editör** (Drawflow): Tokenizer, Embedding, Transformer Block, Encoder Block,
  Attention (MHA/GQA/MQA/MLA), Norm (RMSNorm/LayerNorm), MLP (SwiGLU/GEGLU/GLU/ReLU/GELU/MoE),
  Residual, LM Head node'ları.
- **7 Tokenizer**: Char, BPE, WordPiece, Unigram, SentencePiece, Tiktoken (byte BPE), Word.
  Seçilen veri setinde eğitilir; metin kodlanıp geri çözülebilir.
- **Transformer Block**: Norm→Attn→+→Norm→MLP→+ kompozit bloğu, otomatik residual,
  `n_layer` ile tekrar, KV cache destekli autoregressive attention.
- **Looped Transformer**: `loop_count` ile aynı katmanlar aynı ağırlıklarla birden çok tur
  çalışır; giriş/çıkış katmanları (`loop_prelude`, `loop_coda`), her turda girdiyi yeniden
  verme (`loop_inject`) ve öğrenilen çıkış kapısı (`loop_exit: gate`).
- **Güncel attention/MLP seçenekleri**: MLA, MoE, QK-Norm, NTK-alpha RoPE, NoPE, kayan pencere,
  post/sandwich norm, paralel residual, bağlı embedding.
- **Hazır mimariler**: GPT-2, Modern SwiGLU, Llama-3, Mistral, PaLM, BLOOM, T5 tarzı decoder, BERT
  ve açık modellerin küçük ölçekli karşılıkları: HY-MT1.5, Qwen3, gpt-oss, SmolLM3, DeepSeek-V3,
  Ouro ve Huginn (looped).
- **Çift kod üretimi**: Saf Python (bağımlılıksız) ve PyTorch. İkisi de tek başına çalışan
  scripttir: tokenizer'ı ve modeli kurar, eğitir, metin üretir.
- **Çalıştırma**: Tarayıcıda (Pyodide, yalnızca saf Python) veya yerel Flask sunucuda (saf Python
  ve PyTorch). PyTorch için sunucunun Python'unda `torch` kurulu olmalıdır.
- **Canlı loss grafiği** ve **Metin Üret** paneli: eğitim bitince modele prompt verilir. BERT'te
  `_` yazılan yerler doldurulur.
- **Kaydet/Yükle** (localStorage + JSON dışa/içe aktarma), Undo/Redo.
- **Model istatistikleri**: parametre sayısı, boyut, FLOPs tahmini.
- **Mimari doğrulama**: eksik veya yanlış bağlanmış node, `n_embd % n_head`, GQA grupları, MoE ve
  döngü ayarları. Hatalı tuvalden kod üretilmez, neyin düzeltileceği yazılır.

## Kurulum

```bash
pip install -r requirements.txt
python3 python_core/server.py
# Tarayıcıda: http://localhost:5000
```

5000 doluysa sunucu sıradaki boş porta geçer ve adresi yazar. `LLM_PORT` portu, `LLM_HOST`
dinlenen adresi değiştirir (varsayılan `127.0.0.1`: yalnızca bu bilgisayar).

### Docker

```bash
docker build -t llm-arch .
docker run -p 127.0.0.1:5000:5000 llm-arch
```

## Proje Yapısı

```
python_core/
  server.py             Flask backend (statik servis, /api/run SSE, /api/generate, dataset API)
  autograd.py           micrograd Value sınıfı (referans)
  generate_manifest.py  components/*.py içindeki COMPONENT_META'dan
                        web_ui/js/components_registry.js, tokenizer.py'den
                        web_ui/js/tokenizer_sources.js üretir (sadece AST okur)
  components/*.py       Her node'un COMPONENT_META tanımı (+ referans runtime fn)
web_ui/
  index.html
  css/style.css
  js/
    components_registry.js  Node kataloğu (üretilir, elle düzenlenmez)
    tokenizer_sources.js    Tokenizer sınıflarının kaynağı (üretilir, elle düzenlenmez)
    components.js           Hazır mimari presetleri
    arch_spec.js            Transformer Block ayarları: varsayılanlar, doğrulama, ağırlık
                            boyutları, parametre/FLOPs sayımı (arayüz ve üreticiler ortak kullanır)
    canvas_model.js         Tuvali okur: bağlantılar, hatalar, model tanımı, istatistikler
    app.js                  Editör, sidebar, kaydet/yükle
    runner.js               Tarayıcıda/sunucuda çalıştırma, loss grafiği, metin üretme
    codegen_model.js        Saf Python: attention, MLP/MoE, katman, döngü, encoder
    codegen_pytorch.js      PyTorch üreticisi
    codegen.js              Saf Python üreticisinin geri kalanı (autograd, tokenizer, eğitim)
datasets/                  names.txt, shakespeare.txt + kullanıcı yüklemeleri
tests/                     Otomatik testler (pytest)
```

> **Önemli**: Çalışan model mantığının tek kaynağı `web_ui/js/codegen*.js` dosyalarıdır.
> Tek istisna tokenizer'lardır: `python_core/components/tokenizer.py` içindeki sınıflar üretilen
> koda aynen gömülür. Diğer `components/*.py` fonksiyonları yalnızca referanstır; uygulama
> bunları çalıştırmaz. `components/` altında bir değişiklikten sonra
> `python3 python_core/generate_manifest.py` çalıştırın.

## Testler

```bash
python3 -m pytest tests/ -v
```

Testler tokenizer roundtrip'lerini, sunucuyu ve üretilen kodun her preset için hatasız
eğitildiğini doğrular.

- `test_codegen_js.py` tarayıcıdaki üreticiyi **Node.js** ile çalıştırıp çıkan Python'u koşar.
- `test_pytorch_parity.py` aynı ağırlıklarla saf Python ve PyTorch çıktılarının logit ve
  gradyanlarını karşılaştırır, üretilen PyTorch scriptini eğitir (`torch` gerekir).

Node.js veya `torch` yoksa ilgili testler atlanır.

## Güvenlik Uyarısı

`POST /api/run` gönderilen Python kodunu **sandbox olmadan** subprocess ile
çalıştırır. Bu uygulama **yalnızca yerel/güvenilir ortamda** kullanım içindir.
İnternete veya paylaşılan ağa açmadan önce kimlik doğrulama, sandbox (nsjail/
gVisor/konteyner izolasyonu), kaynak/zaman limitleri ve
non-root kullanıcı eklenmelidir.
