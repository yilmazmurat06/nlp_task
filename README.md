# Özgeçmiş Analizi ve İş İlanı Eşleştirme Sistemi

Bu proje, Türkçe özgeçmişlerden Named Entity Recognition (NER) modeli ile eğitim, deneyim, beceri, sertifika gibi nitelikleri çıkartan ve bir Büyük Dil Modeli (LLM) kullanarak adayların iş ilanlarına uygunluk skorunu hesaplayan modüler bir sistemdir.

## Özellikler

- **NER Modeli**: HuggingFace Transformers (`dbmdz/bert-base-turkish-cased`) kullanılarak eğitilebilir bir NER altyapısı içerir. `src/ner/train.py` altında modelin nasıl eğitileceği, loss ve accuracy (seqeval) metriklerinin TensorBoard ile nasıl loglanacağı yer alır.
- **LLM Değerlendirme**: LangChain ile kurulan entegrasyon üzerinden OpenAI modeli veya yerel bir model (Ollama) ile JSON formatında analiz ve uygunluk skoru gerçekleştirilir.
- **Vektör Veritabanı**: ChromaDB kullanılarak özgeçmişler ve iş ilanları gömülü (embedding) formatta veritabanında saklanır. `paraphrase-multilingual-MiniLM-L12-v2` embedding modeli seçilmiştir.
- **Kullanıcı Arayüzü**: Streamlit ile özgeçmiş yüklenen (.txt formatı) ve sonuç görüntülenebilen interaktif arayüz yapılmıştır.
- **Çevresel Konfigürasyon**: Tüm değişkenler (örn. `OPENAI_API_KEY`, Chroma adresleri) `.env` üzerinden müdahale edilebilir. Nesne tabanlı (OOP) modüller etrafında inşa edilmiştir.

## Kurulum ve Çalıştırma

### 1. Lokal (Geliştirme Ortamı) Kurulumu

**Sistem Gereksinimleri:** Python 3.10+, pip

```bash
# 1. Depoyu klonlayın ve klasöre girin
cd nlp_task

# 2. Sanal ortam (virtual environment) oluşturun ve aktif edin
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 3. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# 4. .env Dosyasını yaratıp konfigürasyonunuzu ayarlayın
cp .env.example .env
# (İçine OPENAI_API_KEY vb. değerlerinizi girin)

# 5. Çalıştırın
streamlit run app.py
```

### 2. Docker ile Çalıştırma

Proje ölçeklenebilir ve bağımsız olması için Dockerize edilmiştir. Docker ve Docker Compose yüklü olmalıdır.

```bash
# 1. Ana dizindeyken docker-compose kullanarak build ve run yapın
docker-compose up -d --build

# 2. Arayüze erişin
# Tarayıcınızdan http://localhost:8501 adresine gidin.
```

## Proje Yapısı

```text
nlp_task/
├── app.py                      # Arayüz ve Ana Yönetici Uygulama (Streamlit)
├── docker-compose.yml          # Konteyner Servis Yapılandırması
├── Dockerfile                  # İmaj Oluşturma Adımları
├── requirements.txt            # Python bağımlılıkları listesi
├── .env.example                # Çevresel değişken şablonu
├── models/                     # NER vb. yerel modellerin kaydedileceği dizin
├── data/                       # Vector DB (Chroma) dosyalarının ve logların kalıcı dizini
└── src/                        # Kaynak kod (Modüler yapı)
    ├── ner/
    │   ├── inference.py        # Çıkarım işlemleri yapan NER Sınıfı
    │   └── train.py            # Eğitimi (Accuracy ve Loss vb. metriklerle TensorBoard kaydı) yapan dosya
    ├── llm/
    │   └── matcher.py          # Çıkarılan nitelikleri ilanla karşılaştıran LLM Sınıfı
    └── db/
        └── vector_store.py     # ChromaDB Vektör Veritabanı arayüzü Sınıfı
```

## Modüller ve Mantık

### Çevresel Konfigürasyon (OOP Yaklaşımı)
Uygulamadaki tüm nesneler `src/` altındaki kendi modüllerinde bir class yapısında tasarlanmıştır (Örn: `JobMatcherLLM`, `VectorStore`, `ResumeNERProcessor`). `__init__` içlerinde tanımlı `.env` referansları ile dışarıdan müdahale edilebilirlik sağlanmıştır. 

### NER Modeli Geliştirme (Tensorboard)
Bir NER modeli eğitmek isterseniz `train.py` dosyasını çalıştırabilirsiniz:
```bash
python src/ner/train.py
```
Tensorboard ile sonuçları görüntülemek için:
```bash
tensorboard --logdir runs
```

### Hata Ayıklama Süreçleri
- "Model Error / ImportError" alırsanız, paketlerin `requirements.txt` üzerinden tam kurulduğundan emin olun.
- LLM entegrasyonu esnasında JSON parse hatası alınırsa API anahtarının .env'de doğru verildiğine veya yerel sunucunun ayakta olduğuna emin olun.
- Loglarda "SQLite3 database ... Chroma": ChromaDB'nin güncel versiyonundan dolayı yaşanan SQLite sorunları için `pysqlite3-binary` vb. çözüm yapılması gerekebilir (Dockerfile'de `python:3.10` kullanılarak default CPython sqlite version gereksinimi karşılanmaktadır).

