# StockMind AI – Gereksinim Dokümanı

## 1. Amaç ve kapsam
Küçük ve orta ölçekli işletmelerin geçmiş satış ve stok verilerini yükleyip analiz edebildiği, 7/15/30 günlük talep tahmini alabildiği ve sipariş önerileri görebildiği, internet üzerinden erişilen bir web uygulaması.

İlk sürümde tahminler **ürün kategorisi** (Kaggle `family`) seviyesinde yapılır. Tekil ürün seviyesi sonraki sürümdedir.

## 2. Kullanıcılar
| Rol | Açıklama |
|---|---|
| İşletme kullanıcısı | Kendi verisini yükler, stok yönetir, tahmin ve sipariş önerilerini görür. |

Her kullanıcı yalnızca kendi işletmesinin verisini görür.

## 3. Fonksiyonel gereksinimler

### 3.1 Hesap
- FR-1: Kullanıcı e-posta ve şifre ile kayıt olur.
- FR-2: Kullanıcı giriş ve çıkış yapar. Oturum JWT ile yönetilir.
- FR-3: Giriş yapmamış kullanıcı yalnızca giriş ve kayıt sayfalarını görebilir.

### 3.2 Veri yükleme
- FR-4: Kullanıcı satış CSV'si (tarih, ürün/kategori, satış miktarı, kampanya) ve stok CSV'si (ürün, mevcut stok, tedarik süresi, birim maliyet) yükler.
- FR-5: Yüklenen dosyanın ilk satırları ön izlemede gösterilir.
- FR-6: Kullanıcı CSV sütunlarını sistemdeki alanlarla eşleştirir.
- FR-7: Sistem veri kalitesini kontrol edip raporlar: eksik değerler, tekrarlanan kayıtlar, negatif satışlar, geçersiz tarihler.
- FR-8: Onaylanan veri temizlenip veritabanına kaydedilir. Bu adımda öğrencinin `ml_engine` temizleme modülleri kullanılır.

### 3.3 Stok yönetimi
- FR-9: Ürün ekleme, güncelleme ve silme.
- FR-10: Ürünleri ada, kategoriye ve stok durumuna göre filtreleme.
- FR-11: Her ürünün mevcut stoğunu ve risk durumunu (normal / kritik / fazla) görüntüleme.

### 3.4 Analiz ve yönetim paneli
- FR-12: Toplam satış, toplam stok miktarı ve riskli ürün sayısını gösterme.
- FR-13: En çok ve en az satılan kategorileri listeleme.
- FR-14: Günlük, haftalık ve aylık satış trend grafikleri.
- FR-15: Mevsimsellik analizi: haftanın günü ve ay etkisi.
- FR-16: Fazla stok tutulan ürünleri listeleme.

### 3.5 Yapay zekâ tahmini
- FR-17: Seçilen kategori için 7, 15 ve 30 günlük satış tahmini.
- FR-18: Geçmiş satışlar ile tahminin aynı grafikte gösterilmesi.
- FR-19: Model performans metriklerinin (MAE, RMSE, MAPE) gösterilmesi.

### 3.6 Akıllı sipariş
- FR-20: Her ürün için stoğun tahmini tükenme tarihini hesaplama.
- FR-21: Önerilen sipariş miktarı: tedarik süresi boyunca tahmini talep + güvenlik stoğu − mevcut stok.
- FR-22: Ürünleri risk seviyesine göre sıralama (kritik / uyarı / normal).
- FR-23: Kritik stok seviyesindeki ürünler için panelde uyarı gösterme.

## 4. Sayfalar
| Sayfa | İçerik | İlgili FR |
|---|---|---|
| Giriş / Kayıt | Form | 1–3 |
| Yönetim paneli | Kartlar (toplam satış, stok, riskli ürün), satış grafikleri, uyarılar | 12–16, 23 |
| Stok yönetimi | Ürün tablosu, filtreler, ekle/düzenle/sil | 9–11 |
| Yapay zekâ tahmin | Kategori seçimi, ufuk (7/15/30), geçmiş+tahmin grafiği, metrikler | 17–19 |
| Akıllı sipariş | Sipariş önerileri tablosu, tükenme tarihi, risk seviyesi | 20–22 |
| Veri yükleme | CSV yükleme, ön izleme, sütun eşleştirme, kalite raporu | 4–8 |

## 5. Veri tabanı gereksinimleri (PostgreSQL)
| Tablo | Ana alanlar |
|---|---|
| `users` | id, email (benzersiz), password_hash, created_at |
| `products` | id, user_id → users, name, category, current_stock, lead_time_days, unit_cost, safety_stock |
| `sales` | id, user_id → users, product_id → products, date, quantity, on_promotion; (product_id, date) benzersiz |
| `uploads` | id, user_id → users, filename, row_count, status, quality_report (JSON), created_at |
| `forecasts` | id, product_id → products, created_at, horizon_days, forecast_date, predicted_quantity, model_version |

- Kullanıcıya bağlı tüm sorgular `user_id` ile filtrelenir.
- `sales(product_id, date)` üzerinde indeks bulunur.
- Kaggle'ın `stores`, `holidays_events`, `oil` ve `transactions` dosyaları model eğitiminde kullanılır; uygulama tablolarına alınmaz.

## 6. Teknik gereksinimler
| Katman | Teknoloji |
|---|---|
| Veri / ML | Python, NumPy, Pandas, Matplotlib, TensorFlow |
| Backend | FastAPI, SQLAlchemy, PostgreSQL |
| Kimlik doğrulama | JWT, bcrypt ile şifre hash |
| Frontend | React (Vite), grafik kütüphanesi |
| Dağıtım | Docker, docker-compose |
| Test | pytest |

## 7. Fonksiyonel olmayan gereksinimler
- Güvenlik: Şifreler hash'lenir, gizli bilgiler `.env` dosyasında tutulur ve repoya girmez. API, kullanıcıların birbirinin verisine erişmesini engeller.
- Doğrulama: CSV yüklemelerinde dosya boyutu ve sütun tipleri kontrol edilir.
- Performans: 100.000 satırlık CSV birkaç saniyede işlenir. Panel 2 saniyeden kısa sürede açılır.
- Veri sızıntısı: Tahmin özellikleri (lag, rolling) yalnızca geçmiş veriden üretilir.
- Sürdürülebilirlik: ML motoru (`ml_engine/`) backend'den bağımsız bir modüldür; backend onu yalnızca fonksiyon çağrısıyla kullanır.

## 8. Veri seti
Kaggle – Store Sales: Time Series Forecasting (`train`, `test`, `stores`, `holidays_events`, `transactions`, `oil`). Stok miktarı, tedarik süresi ve maliyet veri setinde yoktur. Bunlar `data/demo/` altında demo veri olarak üretilir ya da kullanıcı tarafından girilir.
