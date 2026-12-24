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

---

## M1 — Retrieval çekirdeği ve BEIR ablation'ları

### 1. BM25 (sparse retrieval)

**Ne yapıyor:** Sorgudaki kelimeleri dokümanlarda arar. Skor üç şeye bağlı: kelime dokümanda kaç
kez geçiyor (TF, ama `k1` ile doyuma ulaşıyor), kelime korpusta ne kadar nadir (IDF) ve doküman
ne kadar uzun (`b` ile uzunluk normalizasyonu). `bm25s` kütüphanesi, İngilizce stopword listesi ve
Snowball stemmer (PyStemmer) kullanıyoruz; `k1=1.5`, `b=0.75`.

**Neden seçtik:** Klasik, hızlı ve hâlâ güçlü bir baseline. Tüm karşılaştırmalar BM25'e göre yapılıyor.
Qdrant'tan ayrı tuttuk ki tek başına ölçülebilsin.

**Sayılar:** Test nDCG@10: SciFact 0.686, NFCorpus 0.321, FiQA 0.251. Sorgu başına gecikme (p50) 1 ms'nin altında.

**Mülakat soruları:**
1. *BM25'te `k1` ve `b` ne işe yarar?*
   — `k1` terim frekansının doyumunu ayarlar: bir kelimenin 10. tekrarı 1. tekrarı kadar değerli
   değildir. `b` doküman uzunluğu normalizasyonudur: `b=1` tam normalizasyon, `b=0` hiç yok. Uzun
   dokümanlar kelimeleri tesadüfen daha çok içerdiği için cezalandırılır.
2. *BM25 neden FiQA'da zayıf ama SciFact'te güçlü?*
   — SciFact'te sorgular (bilimsel iddialar) ile dokümanlar aynı teknik terimleri paylaşıyor; tam
   kelime eşleşmesi işe yarıyor. FiQA'da sorular günlük dille, cevaplar farklı kelimelerle yazılmış
   (vocabulary mismatch); anlamı yakalamak için dense retrieval gerekiyor.
3. *Hiç ortak kelime yoksa BM25 ne döndürür?*
   — Bizim kodda boş liste. `bm25s` skoru 0 olan dokümanları da döndürüyor; onları atıyoruz, yoksa
   rastgele dokümanlar "sonuç" gibi görünürdü.

### 2. Dense retrieval (embedding + Qdrant)

**Ne yapıyor:** Sorgu ve dokümanlar bir bi-encoder ile vektöre çevrilir (normalize edilmiş, fp16).
Benzerlik = kosinüs. Doküman vektörleri bir kez hesaplanıp diske cache'lenir ve Qdrant'ta (HNSW
indeksi) saklanır. Sorgu anında sadece sorgu encode edilir. Üç model karşılaştırdık:
`bge-small-en-v1.5`, `e5-base-v2`, `bge-base-en-v1.5`. Her modelin kendi prefix'i var
(BGE sorgularına talimat cümlesi, E5'te `query: ` / `passage: `).

**Neden seçtik:** Kelime eşleşmesi olmadan anlamsal benzerliği yakalar. Küçük ve base modelleri
karşılaştırarak "model büyüklüğü ne kadar fark ediyor" sorusunu ölçüyoruz.

**Sayılar:** En iyi tek model bge-base: SciFact 0.740, NFCorpus 0.374, FiQA 0.404. FiQA'da üç model 0.399–0.404 aralığında, aralarında anlamlı fark yok. BM25'e göre en büyük kazanç FiQA'da (+0.15). Sorgu başına gecikme yaklaşık 30–46 ms.

**Mülakat soruları:**
1. *Bi-encoder ile cross-encoder farkı nedir?*
   — Bi-encoder sorgu ve dokümanı ayrı ayrı encode eder; doküman vektörleri önceden hesaplanır,
   arama hızlıdır. Cross-encoder sorgu ve dokümanı birlikte okur; daha isabetli olabilir ama her
   (sorgu, doküman) çifti için model çalıştırmak gerekir, o yüzden sadece ilk N adayda kullanılır.
2. *E5 modelinde `query: ` prefix'ini unutursan ne olur?*
   — Model asimetrik eğitildi: sorgu ve pasaj farklı prefix'le. Prefix'siz kullanmak eğitim
   dağılımından sapmak demek ve skorlar düşer. Prefix'leri model kartından alıp kodda sabitledik.
3. *Qdrant'ta HNSW kullanmak sonuçları etkiler mi?*
   — HNSW yaklaşık (approximate) arama yapar; tam aramaya göre nadiren bazı komşuları kaçırabilir.
   Ürün de HNSW kullanacağı için ölçümü onunla yaptık; sayılar bu küçük kaybı içeriyor.

### 3. Hybrid fusion (RRF ve ağırlıklı)

**Ne yapıyor:** BM25 ve dense listelerini birleştirir.
- **RRF:** `skor(d) = Σ 1 / (k + sıra)`, `k=60`. Sadece sıralara bakar, skor ölçeğinden bağımsızdır.
- **Ağırlıklı:** Her listenin skorları min-max ile 0–1'e çekilir, sonra
  `(1−w)·BM25 + w·dense`. Listede olmayan doküman o listeden 0 alır.

**Neden seçtik:** İki yöntem farklı hatalar yapar; birleştirmek genelde ikisinden de iyidir. RRF
ayar gerektirmez; ağırlıklı fusion `w` ister. `w`'yu sadece dev split'te seçtik (0.3 / 0.5 / 0.7),
test'e hiç bakmadan.

**Sayılar:** Dev'de üç veri setinde de en iyi `w = 0.7` çıktı; bu denediğimiz aralığın üst sınırı
(gerçek optimum daha yüksek olabilir). Test'te ağırlıklı fusion üç veri setinde de en iyi: SciFact 0.761 (BM25'e göre +0.075, %95 CI [+0.047, +0.103]), NFCorpus 0.382 (+0.061), FiQA 0.422 (+0.171). RRF FiQA'da 0.378 ile tek başına dense'in (0.40) altında kaldı: BM25 orada çok zayıf ve RRF iki listeye eşit ağırlık veriyor.

**Mülakat soruları:**
1. *RRF neden skor normalizasyonu gerektirmez?*
   — Sadece sıraları kullanır. BM25 skoru 0–30, kosinüs 0–1 aralığında; bunları doğrudan toplamak
   anlamsız olur. RRF bu sorunu sıralara geçerek çözer.
2. *Ağırlığı neden test setinde seçmedin?*
   — Test setinde ayar yapmak test bilgisini modele sızdırır ve sonucu iyimser gösterir. Bu
   yüzden ayarı dev split'te (SciFact'te train) yaptık, seçim kuralını da test'ten önce sabitledik.
3. *RRF'deki `k=60` ne işe yarar?*
   — Üst sıraların ağırlığını yumuşatır. `k` küçükse 1. sıra çok baskın olur; büyükse sıralar
   arasındaki fark azalır. 60, orijinal makalenin önerdiği ve yaygın kullanılan değer.

### 4. Cross-encoder reranking

**Ne yapıyor:** Hybrid RRF'in ilk 50 adayını cross-encoder ile yeniden sıralar (sorgu + doküman
birlikte okunur). 51–100. adaylar eski sırasında altta kalır ki Recall@100 bozulmasın. İki model:
`bge-reranker-base` ve `ms-marco-MiniLM-L6-v2`. Skor olarak ham logit kullanıyoruz.

**Neden seçtik:** Literatürde reranking genelde en büyük kazancı veren adım. Bunu kendi
veri setlerimizde ölçmek istedik.

**Sayılar:** **Negatif sonuç:** hybrid RRF'e göre her veri setinde nDCG@10'u düşürdü. Holm sonrası anlamlı olanlar: MiniLM-L6 SciFact'te −0.045; bge-reranker-base NFCorpus'ta −0.042 ve FiQA'da −0.030. Diğer üç düşüş anlamlı değil. fp16 ya da sigmoid kaynaklı bir hata olmadığını ayrıca doğruladık.

**Mülakat soruları:**
1. *Neden sigmoid yerine ham logit kullandın?*
   — Sigmoid sıralamayı değiştirmez ama çok düşük skorları sıkıştırır. fp16'da bazı skorlar
   birbirine eşit çıkıyordu (1500 skorun 53'ü) ve eşitlikler doküman ID'sine göre bozuluyordu.
   Logit kullanınca bu beraberlikler kalkıyor.
2. *Reranker'ın gecikme maliyeti nedir?*
   — 50 aday için ek gecikme (p50): MiniLM-L6 yaklaşık 60 ms, bge-reranker-base yaklaşık 220 ms. bge-reranker sorgu başına süreyi hybrid'e göre yaklaşık 6–10 kat artırıyor ve bu veri setlerinde kalite de getirmiyor.
3. *Reranker sonucu kötüleştirirse ne yaparsın?*
   — Önce bunun bir hata olmadığını doğrularım: fp16 ile fp32'yi karşılaştırırım, skor beraberliklerine ve sıralama mantığına bakarım. Sonra bir hipotez kurarım: reranker'lar MS MARCO web sorgularıyla eğitilmiş, bizim veriler ise bilimsel, tıbbi ve finansal; yani domain kayması var. Üstelik ilk aşama zaten güçlü. Bunu test etmenin yolu, literatürle kıyaslanabilir standart ayarda (BM25 top-100) tekrar ölçmek ya da domain'e yakın bir reranker denemek. Sonucu gizlemem, RESULTS.md'de negatif sonuç olarak raporlarım.

### 5. Metrikler ve istatistik

**Ne yapıyor:** `ir_measures` ile sorgu başına nDCG@10, Recall@5/10/100 ve MRR@10 hesaplıyoruz.
İki sistemi karşılaştırırken aynı sorgulardaki farklara bakıyoruz (paired):
- **Paired bootstrap:** Sorguları yerine koyarak 10.000 kez yeniden örnekle, ortalama farkın
  %95 güven aralığını al.
- **Paired randomization testi:** H0 altında her sorgudaki farkın işareti yazı-tura. 10.000 kez
  işaretleri rastgele çevir; gözlenen farktan büyük veya eşit çıkma oranı = p-değeri.
- **Holm düzeltmesi:** Bir veri setinde 9 karşılaştırma var; çoklu test yüzünden tesadüfi
  "anlamlı" sonuç çıkmasın diye p-değerlerini Holm ile düzeltiyoruz.

**Neden seçtik:** Aynı sorgular üzerinde ölçtüğümüz için paired testler çok daha güçlü.
Bootstrap ve randomization dağılım varsayımı yapmıyor. Holm, Bonferroni'den daha az tutucu ama
aynı garantiyi veriyor.

**Sayılar:** Her veri setinde 9 karşılaştırma ve 10.000 resample var. Holm'un neden önemli olduğuna dair bir örnek: SciFact'te dense_e5-base BM25'e göre +0.033; ham p=0.048, ama Holm sonrası p=0.192, yani anlamlı değil. Holm olmasaydı yanlışlıkla "anlamlı" derdik.

**Mülakat soruları:**
1. *Neden ortalama nDCG'ye bakıp "büyük olan kazandı" demiyorsun?*
   — Fark gürültü olabilir. 300 sorguluk bir sette 0.01'lik fark tesadüfen çıkabilir. CI ve
   p-değeri farkın sorgu seçimine ne kadar dayanıklı olduğunu gösteriyor.
2. *Holm nasıl çalışır?*
   — p-değerlerini küçükten büyüğe sırala; i'ncisini `(m − i + 1)` ile çarp, sırayı monoton tut,
   1'de kes. En küçük p en sert düzeltilir, sonrakiler giderek daha az.
3. *Bir sorguda hiç sonuç yoksa ne olur?*
   — Skor 0 sayılır. `ir_measures` o sorguyu sessizce atlardı ve ortalamayı şişirirdi; bunu
   kodda düzelttik ve testini yazdık.

---

## M2 — arXiv demo corpusu, API ve trace

Sayıların hepsi `results/arxiv/` içindeki dosyalardan gelir (ingest.json, index/, test/, cold/,
serve_vram.json). Elle okunan sayılar `results/arxiv/manual_checks.json` dosyasındadır ve öyle
etiketlidir.

### 1. İki geçişli streaming ingest

**Ne yapıyor:** Kaggle zip'indeki JSON satırlarını (açılmış hali 5.799.438.572 bayt, `manual_checks.json`) açmadan, zip'ten akıtarak okur.
1. geçişte her kayıttan sadece id, v1 tarihi ve "kategori eşleşti mi" bilgisini tutar; 2. geçişte
yalnızca seçilen 200.000 makaleyi yazar. Kategori filtresi: cs.CL, cs.LG, cs.AI, cs.IR'den
herhangi biri. Yenilik ölçütü v1 tarihi, eşitlikte arXiv id küçük olan önce.

**Neden:** Tüm dosyayı belleğe almadan "en yeni 200k"yı seçmek için önce hepsini görmek gerekir;
ilk geçiş hafif (id + tarih), ikinci geçiş sadece seçilenleri yazar. Zip'i açmak yaklaşık 5,8 GB disk ister
ve gereksizdir. v1 tarihi kullanılır, çünkü sonraki sürümler eski makaleyi öne taşırdı.

**Sayılar:** 3.294.281 kayıt tarandı, 511.787 eşleşti, 200.000 tutuldu; tarih aralığı 2025-01-03
ile 2026-12-10; ingest 124,9 sn. Latency sorguları: tutulmayan eşleşen makalelerin 200 başlığı
(`random.Random(42)`).

**Mülakat soruları:**
1. *Neden iki geçiş?*
   — "En yeni 200k" global bir sıralama ister; ilk geçişte sadece (id, tarih) tutarak belleği
   küçük tutarım, ikinci geçişte sadece seçilenlerin tam kaydını yazarım.
2. *Neden v1 tarihi, son güncelleme değil?*
   — Son güncelleme eski bir makaleyi "yeni" gösterir. v1 tarihi makalenin ilk yayın zamanıdır ve
   değişmez, bu yüzden sıralama tekrarlanabilir.
3. *Latency sorguları neden tutulmayan makalelerden?*
   — Gerçek sorgulara benzerler ama kendi dokümanlarını corpus'ta bulamazlar; yani "başlığı
   aynen eşleştirme" kolaylığı olmaz. Qrel olmadığı için kalite değil sadece latency ölçülür.

### 2. BM25 cache ve corpus fingerprint

**Ne yapıyor:** BM25 indeksi diske kaydedilir (`retrieval.bm25_cache`, sadece arXiv için açık).
Her dokümanın id, başlık ve metninden hesaplanan bir hash (fingerprint) cache'e, embedding `.npy` dosyalarına ve
Qdrant koleksiyonuna karşı kontrol edilir; hash farklıysa cache yok sayılır ve yeniden kurulur.
Fingerprint en son yazılır: yarım kalmış bir kayıt asla güvenilmez.

**Neden:** M1'deki "nokta sayısı aynıysa koleksiyonu kullan" kontrolü, aynı boyutta ama farklı
içerikli bir corpus'u yakalayamazdı. Fingerprint başlık ve metni de kattığı için bunu kapatır. BEIR cache'leri bir kez
yükseltildi, metrikler değişmedi.

**Sayılar:** BM25 kurulumu 200k makalede 26,4 sn (`index/bm25.json`).

**Mülakat soruları:**
1. *Cache'in bayat kalmasını nasıl önlüyorsun?*
   — Corpus hash'i cache ile birlikte saklanır; açarken hash eşleşmezse cache atılır.
2. *Fingerprint'i neden en son yazıyorsun?*
   — Kayıt sırasında çökersem fingerprint dosyası yoktur, yarım cache kullanılmaz.
3. *Neden BM25 cache'i sadece arXiv'de açık?*
   — BEIR corpusları küçük, kurulum saniyeler sürüyor; 200k'da 26 sn değer. M1 sonuçlarının
   davranışını da değiştirmemek istedim.

### 3. Qdrant payload'ları, HNSW ve "green" bekleme

**Ne yapıyor:** Qdrant noktalarında `doc_id` ile birlikte görüntüleme metadata'sı (yazar, tarih,
kategoriler, URL) saklanır; ancak `search()` aşaması Qdrant'tan `with_payload=["doc_id"]` ile
yalnızca `doc_id` ister. Başlık, yazar, tarih, kategoriler ve URL API tarafında bellekteki corpus'tan
gelir. `qdrant_upload` süresi artık HNSW kurulumunu ve koleksiyonun "green" olmasını beklemeyi de
içerir (M1'deki sadece-yükleme sayısıyla karşılaştırılamaz).

**Neden:** Aramada sadece `doc_id` istemek Qdrant ağ/serileştirme cevabını küçük tutar; noktaların
kendi payload'ında ise koleksiyon dışından incelendiğinde bile metadata hazır bulunur. Upload'ı HNSW
dahil ölçmek, kullanıcının gerçekten beklediği "arama yapılabilir hale gelme" süresini verir.

**Sayılar (corpus encode / upload + HNSW, sn):** bge-small 375,9 / 124,6; bge-base 904,8 / 190,1;
e5-base 943,9 / 210,5. `indexed_vectors_count` bge-small ve bge-base için 198.912 / 200.000,
e5-base için 200.000 (kaynak: `results/arxiv/manual_checks.json`, elle okundu); kalan kısım Qdrant'ın indeksleme eşiğinin altındaki küçük bir segmentte
tam (exact) aranır, durum green. Encode süreleri 5.000 dokümanlık tahminin 1,23–1,29 katı çıktı.

**Mülakat soruları:**
1. *198.912 / 200.000 indekslenmiş vektör bir sorun mu?*
   — Hayır. Kalan vektörler eşik altındaki küçük bir segmentte ve tam arama ile bulunur; sonuç
   eksik olmaz, sadece o kısım HNSW'siz taranır. Durum green.
2. *Payload'da metadata var ama aramada neden sadece `doc_id` istiyorsun?*
   — API açılışta 200k makaleyi bellekte tutuyor ve başlık/özet/yazar gibi alanları buradan okuyor.
   Aramada Qdrant'tan yalnızca `doc_id` çekmek her sorgudaki payload aktarımını küçültür.
3. *Encode süresi tahminin neden 1,25 katı?*
   — Nedeni ölçmedim. Hipotez (doğrulanmadı): 5.000 dokümanlık örnek tüm corpus'u temsil etmiyor
   olabilir, uzun çalışmada GPU ısınması da etkili olabilir. Üç modelde oran tutarlı
   (1,23–1,29). Tahmin kaynağı: `results/arxiv/manual_checks.json`.

### 4. Cold ve warm latency

**Ne yapıyor:** Her config iki kez ölçüldü. İlk geçiş indekslemeden hemen sonra (cold Qdrant/OS
cache) `results/arxiv/cold/`, ikinci geçiş `results/arxiv/test/`. Rapor ikincisini ana tablo olarak
gösterir, ilkini şeffaflık için ekler. Tek sorgu, bir seferde bir sorgu.

**Neden:** Cold sayı, cache ısınmadan önceki ilk kullanıcıyı gösterir (muhtemelen soğuk Qdrant/OS
cache; ayrıca ölçülmedi); warm sayı kararlı durumu. Fark çoğunlukla dense-only config'lerin
`dense_search` aşamasında görünür: dense_bge-base dense_search p50 / p95 warm 15,4 / 25,7, cold
29,7 / 115,7 ms. Bazı hybrid ve rerank config'lerinde cold cezası yok (hybrid_rrf toplam p50 warm
30,3, cold 29,6 ms). İkisini saklamak hangisini seçtiğimi gizlememe yarar.

**Sayılar (toplam p50 / p95, ms, warm):** bm25 1,4 / 8,2; dense_bge-base 24,6 / 36,0;
hybrid_rrf 30,3 / 40,3; hybrid_rrf + MiniLM 90,7 / 109,6; hybrid_rrf + bge-reranker 251,5 / 279,6.
dense_bge-base cold: 40,7 / 125,6. `serve` açılışta her modeli bir kez ısıtır (warm-up); elle
bakınca ilk iki istekte dense_encode 417 ms, ilk rerank 686 ms çıkmıştı (kaynak:
`results/arxiv/manual_checks.json`; muhtemelen soğuk CUDA kernel'leri). Warm-up modelleri ısıtır;
Qdrant araması ilk istekte yine soğuk olabilir.

**Mülakat soruları:**
1. *Neden iki geçiş raporluyorsun?*
   — Cold kuyruk (p95 125,6 ms) ile warm (36,0 ms) çok farklı; sadece güzel olanı göstermek
   yanıltıcı olurdu.
2. *p95 neden p50'den önemli bazen?*
   — Kullanıcı en kötü deneyimleri hatırlar; p95 sorguların %5'inin bundan yavaş olduğunu söyler.
3. *Warm-up neden sayılara girmiyor?*
   — Sunucu açılışında bir kere yapılır, süre ölçülmez ve kaydedilmez; amacı ilk gerçek isteğin
   soğuk kernel yüzünden yavaş olmaması.

### 5. Trace

**Ne yapıyor:** `Pipeline.run` tek sorguyu per-call ayarlarla çalıştırır ve her aşamanın (bm25,
dense, fused, reranked) ilk `trace_depth` dokümanını, aşama sürelerini ve rerank'ın sıra
değişimlerini (`before` / `after`) döndürür. M1'in `search()`'ü bunun ince bir sarmalayıcısıdır,
yani M1 sonuçları değişmedi.

**Neden:** "Sistem neden bu sonucu verdi?" sorusuna cevap vermek; her bileşenin katkısını tek
istekte görmek.

**Sayılar:** Aşama süreleri yukarıdaki tabloda (örn. hybrid_rrf'te dense_encode ~9 ms).

**Mülakat soruları:**
1. *Trace maliyeti ne?*
   — `trace_depth=0` ise hiç aşama listesi tutulmaz; sadece dilimleme yapılır, ihmal edilebilir.
2. *Rerank hareketlerini neden gösteriyorsun?*
   — Cross-encoder'ın sıralamayı nerede değiştirdiğini görürsün; "rerank işe yarıyor mu" sorusunun
   tek sorgu düzeyindeki kanıtı.
3. *M1 sonuçları neden bozulmadı?*
   — `search()` aynı `run`'ı config'in kendi ayarlarıyla çağırıyor; M1 testleri ve metrikleri aynı.

### 6. FastAPI `/search`, kilit ve 422 tasarımı

**Ne yapıyor:** `POST /search` önceden yüklenmiş tek bir `Pipeline`'ı sarar. İstek alanları
verilmezse sunucu varsayılanı kullanılır (hybrid, weighted, bge-base, w=0,7, reranker yok, k=10);
sadece açıkça `"rerank_model": null` rerank'ı kapatır. Yüklenmemiş bir model istenirse 422 ve izinli
değerlerin listesi döner, asla 500 değil. Bir seferde tek istek GPU'da çalışır (kilit). Yazar listesi
300 karakterde kesilir; `rewrite` M3'e kadar sadece `none`.

**Neden:** Her istekte model yüklemek yavaş, hepsini baştan yüklemek hızlı. Kilit, aşama
sürelerini dürüst ve VRAM'i sınırlı tutar. 422 kullanıcıya ne seçebileceğini söyler.

**Sayılar:** Hepsi yüklüyken (3 dense + 2 reranker) sunucu boştayken tüm GPU'da 2067 MiB / 8188
MiB kullanım (Windows masaüstü dahil; `serve_vram.json`).

**Mülakat soruları:**
1. *Neden hepsini baştan yüklüyorsun?*
   — İlk istek model yükleme maliyeti ödemesin; 8 GB GPU'da hepsi 2067 MiB'a sığıyor.
2. *Kilit throughput'u düşürmez mi?*
   — Evet; bilinçli. Amaç latency'yi dürüst ölçmek ve VRAM'i sınırlamak, yük testi M2'nin
   kapsamında değil.
3. *`rerank_model` verilmemesi ile `null` farkı ne?*
   — Verilmemiş: sunucu varsayılanı. Açık `null`: rerank kapalı. Pydantic'te ikisini ayırmak için
   alanın gönderilip gönderilmediğine bakılır.

## M3 — Query rewriting, cited answers ve yerel LLM servisi

Sayılar `docs/DECISIONS.md` (M3) ve `.superpowers/sdd/2026-12-15-m3-generation-rewriting/progress.md`
dosyalarındaki ölçümlerden gelir. Ablation ve answer eval sonuçları henüz yok; gelince bu bölüme
eklenecek.

### 1. Thinking modelleri ve "boş cevap" hatası

**Ne yapıyor:** Gemma 4 ve Qwen3.5 varsayılan olarak cevaptan önce uzun bir akıl yürütme
("thinking") metni üretir. Bu metin `max_tokens` bütçesini (512) yer. Her backend'de ayrı bir
ayarla kapatılır: Gemma'ya `thinkingConfig: {thinkingLevel: "minimal"}`, Ollama'ya
`reasoning_effort: "none"`, vLLM'e `chat_template_kwargs: {"enable_thinking": false}`. Gemini
cevabında `"thought": true` işaretli parçalar atılır. Boş gelen içerik artık `LLMBadResponse`
hatasıdır, cevap sayılmaz.

**Neden:** Kapatılmadan önce Gemma her çağrıda ~509 token üretip sınıra takılıyordu ve soru hiç
çıkmıyordu; Ollama ise `content: ""` döndürüp akıl yürütmeyi ayrı bir alana koyuyordu. Sessizce
boş metin kabul etmek metrikleri bozar: bake-off'ta boş cevap veren bir model daha iyi görünebilirdi.

**Sayılar:** Düzeltmeden sonra Gemma soruları 15–32 token. qwen3.5:4b Ollama'da `reasoning_effort:
"none"` ile 19 token'lık cevap verdi.

**Mülakat soruları:**
1. *Model neden 512 token'da hiçbir şey üretmiyordu?*
   — Thinking modeli bütçeyi akıl yürütmeye harcadı; `finish_reason` "length" (veya MAX_TOKENS)
   idi. Cevap alanı boştu.
2. *Neden boş cevabı hata yapıyorsun, boş string olarak geçmiyorsun?*
   — Boş string bir "cevap" gibi metriklere girer. Hata olunca rewrite orijinal sorguya düşer,
   cevap tarafında "uncited" olarak görünür; yani hata gizlenmez, sayılır.
3. *Thinking'i kapatmak kaliteyi düşürmez mi?*
   — Olabilir; ama bütçe sabitken thinking açık olunca hiç cevap yoktu. Bu kısa görevler
   (sorgu yeniden yazma, kısa cevap) için akıl yürütmesiz mod yeterli; bake-off kaliteyi ölçer.

### 2. Ollama ve vLLM, GGUF ve AWQ

**Ne yapıyor:** Aynı model iki sunucuda çalışır. Ollama geliştirme için (Windows'ta, GGUF 4-bit),
vLLM ölçülen çalıştırmalar için (WSL2'de, AWQ 4-bit, `cyankiwi/Qwen3.5-4B-AWQ-4bit`). İkisi de
OpenAI uyumlu `/chat/completions` sunar, kodda tek istemci (`OpenAICompatClient`) vardır. Serving
benchmark her backend'i ayrı çalıştırır: 50 sabit prompt, eşzamanlılık 1 ve 8; throughput,
latency p50/p95, peak VRAM ve iki backend'in birebir aynı cevap oranı.

**Neden:** vLLM, PagedAttention ve continuous batching ile özellikle eşzamanlı isteklerde
hızlıdır; Ollama kurulumu kolaydır. İkisi aynı anda 8 GB'a sığmaz ve birinin belleği ötekinin
VRAM ölçümüne karışırdı; bu yüzden benchmark her çalıştırmada tek backend ölçer. LLM cache
anahtarında backend ve model vardır, yani iki backend'in çıktıları asla karışmaz.

**Sayılar:** Serving benchmark (`results/llm/serving_bench.json`, 50 prompt, qwen3.5:4b):

| Backend | Eşzamanlılık | token/s | p50 / p95 (ms) | Peak VRAM (tüm GPU) |
|---|---|---|---|---|
| vLLM (AWQ) | 1 | 23,01 | 5882 / 9193 | 5260 MiB |
| vLLM (AWQ) | 8 | 133,06 | 7483 / 10463 | 5310 MiB |
| Ollama (GGUF Q4_K_M) | 1 | 23,07 | 5637 / 8499 | 4374 MiB |
| Ollama (GGUF Q4_K_M) | 8 | 30,1 | 30327 / 58374 | 4374 MiB |

Tek istekte iki backend aynı hızda. 8 eşzamanlı istekte vLLM 5,8 kat daha fazla token üretiyor,
Ollama ise neredeyse hiç hızlanmıyor ve istekler kuyrukta bekliyor (p50 5,4 kat artıyor).
Ollama'nın paralel istek ayarı (`OLLAMA_NUM_PARALLEL`) kontrol edilmedi; farkın bir kısmı o
ayardan gelebilir. Birebir aynı çıktı oranı 0,00: iki taraf da mantıklı cevap veriyor ama
kelimeler farklı (karakter benzerliği medyanı 0,14). VRAM değerleri tüm GPU'dur, arkada
çalışan ~615 MiB (answer set + masaüstü) dahil; vLLM ayrıca `--gpu-memory-utilization 0.65`
ile belleği peşin ayırır. Bu fark yüzünden ablation rewrite'ları vLLM'de 8 paralel istekle
üretildi (sırayla ~3,7 saat sürecekti; ölçülen süre ablation bitince eklenecek).

**Mülakat soruları:**
1. *vLLM neden daha hızlı?*
   — KV cache'i sayfalara bölüp (PagedAttention) bellek israfını azaltır ve gelen istekleri
   sürekli aynı batch'e ekler (continuous batching). Tek istekte fark küçük, eşzamanlılık
   arttıkça büyür.
2. *Aynı model, temperature 0; iki backend neden farklı cevap verir?*
   — Ağırlıklar farklı kuantize (GGUF Q4 ve AWQ 4-bit), kernel'ler ve sayısal işlemler farklı.
   Birebir eşleşme oranı bu farkı ölçer; düşük çıkması beklenir.
3. *GGUF ile AWQ farkı?*
   — GGUF, llama.cpp'nin dosya formatı; CPU/GPU karışık çalışabilir. AWQ, aktivasyonlara göre
   önemli ağırlıkları koruyarak 4-bit kuantize eder; GPU kernel'leriyle vLLM'de hızlı çalışır.

### 3. Model seçimi: VRAM kuralı

**Ne yapıyor:** Aday modelin, sunucunun önceden yüklediği retrieval modelleri ve Windows masaüstü
ile birlikte 8 GB'a sığması şarttır. Ölçüm Ollama `/api/ps` ile, bağlam 8192'de yapıldı.

**Neden:** Demo sunucusu (embedding + reranker) ve LLM aynı GPU'yu paylaşır. Sığmayan model
CPU'ya taşar ve hem yavaşlar hem ölçümleri bozar.

**Sayılar:** Retrieval modelleri + masaüstü 2067 MiB. qwen3.5:9b 6091 MiB (751 MiB'ı CPU'ya
taşmış) → toplam 8158 / 8188 MiB, elendi. qwen3.5:4b 3209 MiB → toplam 5276 MiB, seçildi.

**Mülakat soruları:**
1. *Neden daha büyük modeli seçmedin?*
   — Kalite karşılaştırmasından önce bir "sığma" şartı vardı; 9B bağlam 8192'de sığmadı ve
   kısmen CPU'ya taştı.
2. *VRAM'i neden bağlam 8192'de ölçtün?*
   — KV cache bağlam uzunluğuyla büyür; gerçek kullanımdaki bağlamda ölçmek gerekir, varsayılan
   kısa bağlam yanıltır.

### 4. Query rewriting: rewrite, multi-query, HyDE

**Ne yapıyor:** Sorgu, retrieval'dan önce LLM ile değiştirilir. `rewrite`: tek, daha açık bir
sorgu. `multi_query`: orijinal sorgu + 3 farklı sorgu, sonuçlar RRF ile birleştirilir. `HyDE`: sorguya cevap
veren varsayımsal bir paragraf yazılır ve sorgu yerine o paragraf embed edilir. Çıktı
ayrıştırılamazsa (giriş cümlesi, boş cevap, güvenlik engeli) orijinal sorguya dönülür ve bu
"fallback" olarak sayılır. HyDE'de baştaki "Here is a passage:" gibi satırlar atılır.

**Neden:** Kullanıcı sorguları kısa ve belirsizdir; yeniden yazma kelime uyuşmazlığını azaltabilir.
HyDE, sorgu ile doküman arasındaki biçim farkını kapatır (soru yerine doküman gibi bir metin).
Pre-registered analiz: bm25, dense_bge-base, hybrid_weighted × 3 mod, veri seti başına Holm
düzeltmesi.

**Sayılar:** BEIR dev'de 30 sorgu × 3 mod, qwen3.5:4b: format uyumu üç modda da 1,0; sorgu başına
3,80 / 2,89 / 4,22 sn (rewrite / multi_query / HyDE). Test seti için tahmin: 1271 sorgu × ~10,9 sn
≈ 3,9 saat (Ollama).

**Test sonucu (72 run, 2026-12-19):** Ana analizde (veri seti başına 9 karşılaştırma, Holm)
rewriting en iyi sistemi (`hybrid_weighted`) hiçbir yerde anlamlı şekilde geçmedi.
- **SciFact:** Hiçbir fark anlamlı değil.
- **NFCorpus:** Tek kazanç `bm25` + multi_query: +0,023 nDCG@10. `bm25` + HyDE: −0,048.
- **FiQA:** 9 karşılaştırmanın 6'sı anlamlı şekilde kötü (bütün rewrite ve HyDE), iyisi yok. En büyük kayıp HyDE'de:
  `hybrid_weighted` 0,422 → 0,304.

Sonuç: rewrite varsayılan olarak kapalı kalıyor. Her sorgu ~3–4 sn LLM çağrısı ekliyor ve kalite
artışı getirmiyor. Bu bir negatif sonuç ve önceden kaydedildiği için güvenilir.

**Mülakat soruları:**
1. *HyDE'nin riski ne?*
   — Model kaynakta olmayan ayrıntılar uydurur. Bu paragraf sadece arama için kullanılır, cevap
   olarak gösterilmez; ama yanlış konuya kayarsa retrieval'ı da kaydırır.
2. *Fallback neden önemli?*
   — LLM'in format hatası arama sistemini çökertmemeli; orijinal sorguyla devam edilir ve hata
   oranı ayrı raporlanır.
3. *Neden analizi önceden kaydettin (pre-registration)?*
   — 72 run'dan sonra en iyi görüneni seçersem şans eseri farkları bulurum. Hangi 9
   karşılaştırmanın ana sonuç olduğunu sonuçlardan önce yazdım, kalanları "exploratory".
4. *Rewriting işe yaradı mı?*
   — Çoğunlukla hayır. FiQA'da HyDE nDCG@10'u 0,42'den 0,30'a düşürdü. Küçük bir modelin uydurduğu
   "cevap paragrafı" finans forumu metninden uzaklaşıyor. Tek anlamlı kazanç zayıf bir retriever'da
   (NFCorpus BM25 + multi_query, +0,023). Güçlü bir hybrid retriever'ın üstüne rewrite eklemek
   gecikme getiriyor, kalite getirmiyor.

### 5. Leakage kontrolü ve Tukey eşiği

**Ne yapıyor:** Gemma, indekslenmiş makale özetlerinden soru üretir. Soru ile kaynak özet
arasındaki kelime örtüşmesi (token Jaccard) ölçülür. Eşik: dev slice'taki dağılımın Tukey üst
sınırı, Q3 + 1,5 × IQR. Testte bu sınırın üstündeki sorular atılır.

**Neden:** Soru özetten kelimesi kelimesine kopyalanırsa BM25 doğru makaleyi kolayca bulur ve
retrieval olduğundan iyi görünür. Kural test cevapları üretilmeden önce yazıldı; sabit bir sayı
(ör. 0,5) keyfi olurdu. Tukey kuralı sadece aykırı değerleri atar, kopyalama yoksa hiçbir şey
düşmez.

**Sayılar:** Eşik, answer set bitince dev slice'tan hesaplanacak.

**Mülakat soruları:**
1. *LLM ile ürettiğin değerlendirme setinde en büyük risk ne?*
   — Sızıntı (soru kaynağı kopyalar) ve LLM'in kendi stilini ödüllendirmesi. Birincisi için
   Jaccard eşiği, ikincisi için sahibin elle etiketlediği örnek ve kappa.
2. *Eşiği neden testte değil dev'de belirledin?*
   — Testte belirlersem eşik test sonucuna uydurulmuş olur.

### 6. LLM hakem, Cohen's kappa ve prevalans

**Ne yapıyor:** Cevaplar atomik iddialara bölünür; her iddia, atıf yaptığı kaynağa karşı Gemma
tarafından "destekleniyor mu" diye değerlendirilir (claim-level faithfulness). Hakemin güvenilirliği
üç yoldan kontrol edilir: sahibin 150 iddiayı kör etiketlemesi, yerel bir NLI modeli ve daha güçlü
bir Gemini modeliyle çapraz kontrol. Uyum Cohen's kappa ile, bootstrap %95 güven aralığıyla
raporlanır; her kappa'nın yanında iki tarafın "evet" oranı (prevalans) da yazılır.

**Neden:** Ham uyum yüzdesi şansla uyumu saymaz; kappa sayar. Ama bir taraf neredeyse hep "evet"
derse kappa yanıltıcı derecede düşük çıkabilir (prevalans paradoksu), bu yüzden prevalans
yanında verilir. Çapraz kontrol ücretli anahtarla yapılır ve kodda bir token bütçesi ile sınırlıdır.

**Sayılar:** Sonuçlar Step 9–10'dan sonra.

**Mülakat soruları:**
1. *Neden doğruluk yüzdesi değil kappa?*
   — İki rastgele etiketleyici de, "evet" oranı yüksekse, yüksek yüzde uyum gösterir. Kappa
   şansla beklenen uyumu çıkarır.
2. *Kappa'nın zayıf yanı?*
   — Dengesiz sınıflarda düşük çıkabilir; bu yüzden prevalansı ve n'i birlikte raporluyorum.
3. *LLM hakemine neden güveniyorsun?*
   — Tek başına güvenmiyorum: insan etiketi, LLM'siz bir NLI kontrolü ve daha güçlü bir modelle
   uyumunu ölçüp raporluyorum.

### 7. Faithfulness ve abstention

**Ne yapıyor:** Bir cevabın faithfulness değeri = desteklenen iddia sayısı / hakemin karar
verebildiği iddia sayısı. Geçerli atfı olmayan iddia, hakeme sorulmadan "desteklenmiyor" sayılır.
Model kaynaklar yetmediğinde tam olarak "Not enough evidence in the corpus." yazmalıdır; bu cümle
(büyük/küçük harf, boşluk ve noktalama farkı gözetilmeden) geçiyorsa cevap abstention sayılır.
Abstain eden cevaplar faithfulness'a girmez, ayrı bir oran olarak raporlanır. Retrieval taramasının
"indeksteki bir makale bunu cevaplıyor olabilir" dediği (flagged) unindexed soruların abstention
oranı ayrı yazılır.

**Neden:** "Bilmiyorum" diyen cevap yanlış iddia içermez; faithfulness'a 1,0 diye girseydi, çok
abstain eden model daha sadık görünürdü. Sabit cümle, abstention'ı LLM'e sormadan ve tekrar
üretilebilir şekilde ölçmeyi sağlar; bedeli, başka kelimelerle reddi kaçırmasıdır. Flagged
sorularda abstain etmek açıkça doğru değildir, o yüzden karışmaları "unindexed" oranını bozardı.

**Sayılar:** eval-answers ve judge-answers çalıştıktan sonra.

**Mülakat soruları:**
1. *Faithfulness ile doğruluk (correctness) farkı?*
   — Faithfulness, cevabın kaynaklara dayanıp dayanmadığını ölçer; kaynak yanlışsa sadık bir
   cevap da yanlış olabilir. Doğruluk için altın cevap gerekir, bizde altın doküman var.
2. *Atıfsız iddiayı neden desteklenmiyor sayıyorsun?*
   — Kullanıcı neye dayandığını kontrol edemez; ayrıca hakemi hangi kaynağa karşı soracağımı
   bilemem. Kural modelleri atıf yapmaya zorlar.
3. *Abstention'ı neden LLM hakemine sormuyorsun?*
   — Sabit cümle ucuz, deterministik ve tekrar üretilebilir. Hakem gürültüsünü bir metriğe daha
   taşımak istemedim. Bedeli: başka kelimelerle yapılan red abstention sayılmaz, bu bir sınırlama.

### 8. Pre-registration ve Holm düzeltmesi

**Ne yapıyor:** Rewrite ablation'ında ana analiz sonuçlardan önce yazıldı: 3 config (bm25,
dense_bge-base, hybrid_weighted) × 3 mod, `none`'a karşı, nDCG@10, veri seti başına 9
karşılaştırma. Her biri için paired bootstrap %95 CI ve randomization testi (10.000 tekrar).
p-değerleri Holm ile düzeltilir: p'ler küçükten büyüğe sıralanır, i'nci p (m − i + 1) ile
çarpılır, sonuç önceki düzeltilmiş p'den küçük olamaz. Kalan 5 config "exploratory" diye ayrı
raporlanır (veri seti başına 24 karşılaştırma üzerinden Holm).

**Neden:** 72 karşılaştırmada %5 eşikle yalnızca şansla birkaç "anlamlı" sonuç çıkar. Ana
soruyu önceden sabitlemek, sonuca bakıp hipotez seçmeyi engeller. Holm, Bonferroni kadar
güvenli (ailedeki hata oranını korur) ama daha az tutucudur. Tüm grid ana analiz olsaydı Holm
veri seti başına 24 karşılaştırma üzerinden yapılır ve p ≈ 0,004 gibi sınırda etkiler anlamsız
çıkardı; bu yüzden ana analiz 9 karşılaştırmayla sınırlı tutuldu.

**Sayılar:** Ablation çalıştıktan sonra.

**Mülakat soruları:**
1. *Holm ile Bonferroni farkı?*
   — Bonferroni her p'yi m ile çarpar. Holm sıralı gider: en küçük p'yi m ile, sonrakini m − 1
   ile... Aynı hata kontrolü, daha fazla güç.
2. *Neden veri seti başına düzeltme?*
   — Her veri seti ayrı bir soru ("SciFact'te rewrite işe yarıyor mu?"). M1'de de bu kural
   kullanıldı, tutarlılık için korundu.
3. *Exploratory sonuçlar ne işe yarar?*
   — Yeni hipotez önerir ama kanıt sayılmaz; raporda öyle etiketlenir.

### 9. Kuantizasyon ve KV cache

**Ne yapıyor:** 4-bit kuantizasyonda her ağırlık 16 bit yerine 4 bitle saklanır. 4B parametreli
bir model için ağırlıklar ~2 GB'a iner. Üretim sırasında her token'ın key/value vektörleri KV
cache'te tutulur; bu bellek bağlam uzunluğu ve eşzamanlı istek sayısıyla büyür. vLLM'de
`--gpu-memory-utilization 0.65` GPU'nun ne kadarını alacağını, `--max-model-len 8192` en uzun
bağlamı, `--max-num-seqs 16` aynı anda işlenen istek sayısını sınırlar.

**Neden:** 8 GB'lık GPU'da LLM, retrieval modelleri ve masaüstü birlikte çalışmalı. Kuantizasyon
olmadan 4B model (16 bit, ~8 GB) tek başına sığmazdı. Qwen3.5 hibrit (Mamba) bir model;
varsayılan 256 eşzamanlı dizi için gereken Mamba cache blokları sığmadı, 16'ya indirildi (benchmark
en fazla 8 kullanır).

**Sayılar:** qwen3.5:4b Ollama'da bağlam 8192'de 3209 MiB (ağırlık + KV cache + ek yük). vLLM
boşta iken tüm GPU 5258 MiB.

**Mülakat soruları:**
1. *4-bit kuantizasyonun bedeli?*
   — Biraz kalite kaybı ve backend'ler arası birebir farklı çıktılar. Kazanç: 4 kat daha az
   bellek ve çoğu zaman daha hızlı üretim.
2. *Bağlam uzunluğu VRAM'i neden etkiler?*
   — KV cache her token için katman başına key ve value tutar; bağlam ve eşzamanlı istek arttıkça
   doğrusal büyür.
3. *`gpu_memory_utilization`'ı neden 0,65 yaptın?*
   — vLLM bu oranı peşin ayırır. Kalan kısım retrieval modelleri ve masaüstü içindir; 0,9 gibi bir
   değer demo sunucusunu dışarıda bırakırdı.

## M4 — Evidence gate ve tekrarlar arası fark

Sayılar `results/arxiv/gate/` ve `results/arxiv/variance/` dosyalarından gelir. Judge sonucuna bağlı
faithfulness sütunu henüz yok; gelince eklenecek.

### 1. Selective prediction: coverage ve risk

**Ne yapıyor:** Sistem her soruya cevap vermek zorunda değil. Coverage, cevaplanan soruların payı.
Risk, cevaplananlar içindeki hata payı. Burada hata retrieval düzeyinde tanımlı: doğru makale 5
kaynağın içinde yoksa ya da cevaplanmaması gereken bir soru cevaplanmışsa hata sayılır.

**Neden:** Sadece doğruluğa bakmak yanıltır. Hiç cevap vermeyen bir sistemin riski sıfırdır ama işe
yaramaz. İki sayı birlikte okunmalı.

**Sayılar:** Yerel model tek başına coverage 0,739, risk 0,079. Gate eklenince coverage 0,062, risk 0.
Bu sıfır yalnızca 15 cevaba dayanıyor; gerçek risk için %95 üst sınır hâlâ yaklaşık %18.

**Mülakat soruları:**
1. *Risk sıfıra indi, neden başarı saymıyorsun?*
   — Coverage %74'ten %6'ya düştü ve cevaplanabilir soruların %92,5'i reddedildi. Risk, cevap
   vermeyerek düştü.
2. *15 cevapta sıfır hata ne kadar güven verir?*
   — Az. 15 denemede sıfır hata, gerçek oran %18 iken bile %5 olasılıkla görülür.
3. *Neden risk judge ile değil retrieval ile ölçüldü?*
   — Gate yalnızca retrieval'ı görür. Göremediği bir şeye göre kalibre etmek anlamsız olurdu. Cevap
   düzeyindeki ölçüm ikincil sonuç.

### 2. Risk–coverage eğrisi ve AURC

**Ne yapıyor:** Sorular güven skoruna göre sıralanır. En güvenilenden başlayıp her adımda bir soru
daha eklenir ve o ana kadarki risk çizilir. AURC bu risklerin ortalaması; düşük olması iyi.

**Neden:** Eşik seçmeden sinyalleri karşılaştırmayı sağlar. İyi bir sinyal hataları sıralamanın
sonuna iter.

**Sayılar:** Kalibrasyon setinde logistic 0,345, reranker skoru 0,360, margin 0,366, agreement 0,372.
Farklar küçük; hiçbir sinyal belirgin üstün değil.

**Mülakat soruları:**
1. *AURC neyi ölçer, neyi ölçmez?*
   — Skorun hataları ne kadar iyi sıraladığını ölçer. Seçilen eşiğin iyi olup olmadığını söylemez.
2. *Logistic'in AURC'si neden cross-validation ile hesaplandı?*
   — Ağırlıkları aynı veriden öğreniyor. Kendi eğitim verisinde ölçülse haksız avantajı olurdu.
3. *Kalibrasyon ve test AURC'leri karşılaştırılabilir mi?*
   — Hayır. AURC, setteki cevaplanamaz soru oranına da bağlı ve bu oran iki sette farklı.

### 3. Logistic gate ve eşik kuralı

**Ne yapıyor:** Üç sinyal (en yüksek reranker skoru, ilk iki sonuç arasındaki fark, BM25 ile dense'in
ilk 10'daki ortaklığı) standartlaştırılır ve logistic regression ile tek skora iner. Kural: risk en
fazla %10 olacak şekilde en geniş coverage. Skor eşiğin altındaysa LLM çağrılmaz.

**Neden:** Kural sonuçlardan önce yazıldı. Eşik testten önce `configs/arxiv/gate.yaml` ile
donduruldu; böylece test sonucu eşiği etkileyemedi.

**Sayılar:** Hiçbir eşik %10'a ulaşmadı. Kural gereği en düşük riskli nokta alındı: eşik 0,556,
coverage 0,10, risk 0,111.

**Mülakat soruları:**
1. *Neden scikit-learn değil de scipy?*
   — Üç ağırlıklı bir model için yeni bağımlılık gerekmiyordu; `scipy.optimize` zaten vardı.
2. *Eşik kötü çıkınca neden düzeltmedin?*
   — Test sonucunu gördükten sonra eşiği değiştirmek teste uydurmak olurdu. Olumsuz sonuç olduğu
   gibi raporlandı.
3. *Gate tuzak soruları neden yakalayamaz?*
   — Tuzak sorunun kaynak makalesi index'te. Retrieval onu bulur ve güvenli görünür; yanlış olan
   detay soruda.

### 4. Kalibrasyon ve test dağılımı aynı değilse

**Ne yapıyor:** Kalibrasyon setinin %44'ü cevaplanamaz (180'de 80), testin %17'si (241'de 41).

**Neden önemli:** Eşik bir hata oranına göre seçiliyor. Cevaplanamaz soru çoksa aynı riske ulaşmak
için çok daha sıkı bir eşik gerekir. O eşik daha kolay bir karışımda gereksiz yere reddeder. Bu, sonuç
için en olası açıklama ama ayrıca test edilmedi.

**Mülakat soruları:**
1. *Bunu baştan nasıl önlerdin?*
   — Kalibrasyon setini beklenen kullanım karışımıyla kurardım ya da örnekleri o karışıma göre
   ağırlıklandırırdım.
2. *Şimdi yeniden ağırlıklandırsan olur mu?*
   — Keşif amaçlı olur ve öyle etiketlenir. Kesin sonuç için yeni bir test seti gerekir.
3. *Gate'i yine de tutmanın anlamı var mı?*
   — Kod ve ölçüm duruyor, `/ask` içinde varsayılan olarak kapalı; istekte `"gate": true` ile açılıyor. Bu haliyle modelin kendi
   çekimserliği daha iyi.

### 5. Temperature 0 neden aynı cevabı garanti etmez

**Ne yapıyor:** Aynı 247 soru aynı ayarlarla 3 kez soruldu. Her tekrar cache'te ayrı anahtar
kullanır, yani cevaplar gerçekten yeniden üretilir.

**Neden:** Temperature 0 en olası token'ı seçer. Ama GPU'da kayan nokta toplamı işlem sırasına bağlı.
vLLM eşzamanlı istekleri farklı gruplar halinde işlediğinde skorlar çok az oynar; iki token başa baş
ise seçim değişir ve metnin devamı ayrılır.

**Sayılar:** Yerel model concurrency 8'de: metin soruların %35,2'sinde, atıf kümesi %4,9'unda, cevap
verme kararı %0,8'inde değişti. Concurrency 1'de üç tekrar birebir aynı: üç ölçümde de %0. Gemini
Flash Lite'ın aynı gün ücretli katmanda yapılan üç tekrarı da birebir aynı çıktı. Beş gün önce
ücretsiz katmanda yapılan koşuyla karşılaştırınca ise metin 247 sorunun 90'ında (%36,4) farklı. O
karşılaştırmada hem gün hem katman değiştiği için sebep ayrılamıyor.

**Mülakat soruları:**
1. *Seed sabit, neden fark var?*
   — Seed örneklemeyi sabitler. Temperature 0'da zaten örnekleme yok; fark hesaplamanın kendisinden.
2. *Bu fark metrikleri bozar mı?*
   — Metin sık değişiyor ama karar ve atıflar nadiren. Metriklerin dayandığı kısım büyük ölçüde sabit.
3. *Batching'in etkisini nasıl ayırırsın?*
   — Aynı tekrarları concurrency 1'de yapıp 8 ile karşılaştırarak. Concurrency 1'de hiç fark çıkmadı,
   8'de metinlerin üçte biri değişti; yani fark batching'den geliyor.
