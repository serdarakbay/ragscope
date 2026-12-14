# Öğrenme Notları

Bu dosya benim için. Her bileşen için şunlar var: ne yapıyor, neden seçtik, sayılar ne gösterdi
ve mülakatta cevaplayabilmem gereken 3 soru (örnek cevaplarıyla). Her milestone sonunda güncellenir.

---

## M0 — Kurulum

### 1. uv, sabitlenmiş bağımlılıklar ve lock dosyası

**Ne yapıyor:** `uv` Python sürümünü (3.11), sanal ortamı (`.venv`) ve paketleri yönetir.
`pyproject.toml` içinde her paket `==` ile sabitlenmiştir; `uv.lock` ise alt bağımlılıklar dahil
her paketin tam sürümünü ve hash'ini kaydeder.

**Neden seçtik:** Tek araçla hem Python sürümü hem ortam hem lock dosyası. Aynı lock dosyası hem
Windows'ta (CUDA torch) hem Linux CI'da (CPU torch) çalışır. Sonuçların tekrar üretilebilmesi için
"bende çalışıyordu" durumunu ortadan kaldırır.

**Sayılar:** İlk `uv sync` (84 paket, CUDA torch dahil) 5 dk 28 sn sürdü. Kurulan torch: `2.15.0+cu134`, `torch.cuda.is_available()` = `True`, GPU: RTX 4060 Laptop.

**Mülakat soruları:**
1. *`pyproject.toml`'da sürüm sabitlemek ile lock dosyası arasındaki fark ne?*
   — `pyproject.toml` benim doğrudan kullandığım paketleri sabitler. Lock dosyası onların
   bağımlılıklarını da (transformers, tokenizers vb.) tam sürüm ve hash ile sabitler. Sadece
   doğrudan paketleri sabitlersem bir alt bağımlılık güncellenip sonuçları değiştirebilir.
2. *Neden Windows'ta CUDA, Linux'ta CPU torch kuruyorsun?*
   — Deneyler laptop GPU'sunda koşuyor, CUDA şart. CI'da GPU yok ve CUDA wheel'i çok büyük;
   CPU sürümü testleri hızlı tutar. `tool.uv.sources` içinde platform marker'ı ile ayırdım.
3. *Biri repoyu klonladığında aynı ortamı nasıl elde eder?*
   — `uv sync --locked`. `--locked` lock dosyası `pyproject.toml` ile uyuşmuyorsa hata verir,
   böylece sessizce farklı sürüm kurulmaz. CI da aynı komutu kullanıyor.

### 2. Config sistemi (YAML + pydantic) ve seed

**Ne yapıyor:** Her deney bir YAML dosyası. `load_config` dosyayı okur, varsa `base:` ile
gösterilen dosyayı önce yükleyip üstüne birleştirir (deep merge, alt dosya kazanır), sonra pydantic
ile doğrular. Bilinmeyen anahtar hata verir. `set_seed` Python `random`, numpy ve torch'u
aynı seed ile başlatır.

**Neden seçtik:** "Her ablation bir config dosyası" kuralı sayesinde her sonuç, onu üreten
dosyaya bağlanabiliyor. `base:` kalıtımı tekrarı azaltıyor. Yazım hatalarını yakalamak için
`extra="forbid"` kullandım: `retreiver: bm25` gibi bir hata sessizce varsayılan değere düşerse
yanlış deneyin sonucunu raporlamış olurum.

**Sayılar:** 5 test (4 config, 1 seed) geçiyor. Tüm test paketi: 10 test, 7,3 sn (yerel, Qdrant dahil).

**Mülakat soruları:**
1. *Config'te bilinmeyen anahtarı neden reddediyorsun?*
   — Sessiz hata en tehlikelisi. Yanlış yazılmış bir anahtar yok sayılırsa deney varsayılan
   ayarla koşar ama ben başka bir ayarı ölçtüğümü sanırım. Hata vermek ucuz, yanlış tablo pahalı.
2. *`base:` yolu neden config dosyasına göre çözülüyor da çalışma dizinine göre değil?*
   — Komutu hangi klasörden çalıştırırsam çalıştırayım aynı sonucu almalıyım. Bunun için bir test
   var: testte çalışma dizinini değiştirip yine aynı sonucu aldığımı kontrol ediyorum.
3. *Seed sabitlemek tam determinizm sağlar mı?*
   — Hayır. GPU'da bazı işlemler (ör. bazı cuDNN çekirdekleri, atomik toplamalar) deterministik
   değildir ve LLM servisleri batch'e göre farklı çıktı verebilir. Seed varyansı azaltır ama
   ortadan kaldırmaz; bu yüzden M4'te aynı config'i 3 kez koşup değişimi ayrıca ölçüyoruz.

### 3. Qdrant (Docker) ve fixture veri seti

**Ne yapıyor:** Qdrant vektör veritabanı Docker Compose ile ayağa kalkıyor (`v1.20.3`, port 6333).
Fixture veri seti BEIR formatında 30 doküman, 10 sorgu ve elle yazılmış relevans etiketleri içeriyor.
`load_beir_dir` tüm veri setlerini aynı `Dataset` yapısına çeviriyor.

**Neden seçtik:** Qdrant tek komutla kurulan, belgeleri iyi, payload ve filtre destekleyen bir vektör
DB. Docker sayesinde kurulumu herkes için aynı. Fixture sayesinde testler ve CI hiçbir şey
indirmeden 2 dakikanın altında koşuyor.

**Sayılar:** Qdrant health check: `healthz check passed`. Fixture: 30 doküman, 10 sorgu, 16 relevans etiketi.

**Mülakat soruları:**
1. *BM25'i neden Qdrant'a koymadın?*
   — BM25'i tek başına ölçebilmek istiyorum. `bm25s` ile ayrı tutunca BM25, dense ve hybrid
   birbirinden bağımsız modüller oluyor ve her birinin katkısı ayrı ayrı ölçülebiliyor.
2. *Fixture veri seti ne işe yarar, gerçek veri yerine neden onu kullanıyorsun?*
   — Testlerin hızlı, deterministik ve internetsiz koşması için. Gerçek veri setleri indirme ve
   GPU gerektirir; CI'da bunlar yok. Fixture kodun doğruluğunu test eder, BEIR ise sonuçları ölçer.
3. *qrels içinde olmayan bir dokümana referans varsa ne olur?*
   — `load_beir_dir` `ValueError` fırlatır. Sessizce atlarsam recall hesabı yanlış olur, çünkü
   bulunması imkansız bir "relevant" doküman paydada kalır.
