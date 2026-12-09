# StockMind AI

Yapay zekâ destekli stok yönetimi ve talep tahmin platformu (full stack + veri bilimi + derin öğrenme).

## Klasör yapısı

```
stockmind-ai/
├── data/
│   ├── raw/kaggle-store-sales/  Kaggle CSV'leri (train, test, stores, holidays_events, transactions, oil)
│   ├── demo/                    Stok, tedarik süresi, maliyet (Kaggle'da olmayan demo veri)
│   └── processed/               Temizlenmiş / birleştirilmiş veri
├── notebooks/                   Veri inceleme, temizleme, EDA
├── ml_engine/                   Veri yükleme/temizleme, analiz, özellik mühendisliği, tahmin motoru
├── backend/app/                 FastAPI: api, core, db, models, schemas, services
├── frontend/src/                React: pages (Auth, Dashboard, StockManagement, Forecast, SmartOrder, DataUpload), components, services
├── models/                      Eğitilmiş modeller
├── reports/figures/             Grafikler ve raporlar
├── tests/                       Sistem testleri
├── docs/                        Dokümantasyon
├── CLAUDE.md                    Claude çalışma kuralları
├── requirements.txt
├── .env.example
└── docker-compose.yml
```

## Dokümanlar
- [Gereksinim dokümanı](docs/requirements.md)
- [Claude çalışma kuralları](CLAUDE.md)

## Kurulum

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # değerleri doldur
docker compose up -d db     # PostgreSQL
```

Kaggle veri setini indirip `data/raw/kaggle-store-sales/` altına koy.

## Yol haritası

| Hafta | Aşama | Sorumlu |
|---|---|---|
| 1 | Proje kurulumu ve veri hazırlama | Öğrenci + Claude |
| 2 | Veri analizi ve özellik mühendisliği | Öğrenci |
| 3 | TensorFlow model geliştirme | Öğrenci (Claude destekli) |
| 4 | Akıllı stok ve sipariş motoru | Claude destekli |
| 5 | Backend ve veri tabanı | Claude destekli |
| 6 | Frontend ve API entegrasyonu | Claude destekli / Ortak |
| 7 | İleri özellikler ve sistem testleri | Ortak |
| 8 | Yayınlama ve proje sunumu | Ortak |
