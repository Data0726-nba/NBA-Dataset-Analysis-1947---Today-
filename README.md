# 🏀 NBA Analytics

NBA verileriyle maç, oyuncu ve sezon tahmini yapan; takımları ve oyuncuları karşılaştıran bir Streamlit uygulaması.

**Canlı uygulama:** [nba-dataset-analysis.streamlit.app](https://nba-dataset-analysis.streamlit.app)

![Maç Tahmini sekmesi](assets/screenshots/winner.png)

Ham veri 1947'ye kadar uzanır. Uygulama ve modeller, ayrıntılı istatistiklerin bulunduğu 2000 sonrası döneme odaklanır. Arayüz altı dilde kullanılabilir: Türkçe, İngilizce, Almanca, İspanyolca, İtalyanca ve Fransızca.

## Neler yapabilirsiniz?

| Sekme | İçerik |
|---|---|
| **Maç Tahmini** | Fikstürdeki bir maçın veya seçtiğiniz iki takımın kazanma olasılığı ve tahmini etkileyen faktörler (SHAP). Farklı sezonların takımlarını da eşleştirebilirsiniz. |
| **Oyuncu Tahmini** | Oyuncunun sıradaki maçı için sayı, ribaund ve asist tahmini. Rakip, saha, ilk beş ve eksik takım arkadaşları değiştirilebilir. |
| **Takım Analizi** | Sezonlara göre sayı, üçlük oranı, tempo ve saha avantajı; art arda maçların ve 2020 Bubble'ın etkisi; takım oyun tarzı haritası. |
| **Benzer Oyuncular** | Seçilen oyuncu-sezona en çok benzeyen 5 oyuncu ve radar grafiğiyle karşılaştırma. |
| **Maç Merkezi** | 2000-01'den bugüne maçların çeyrek skorları, takım ve oyuncu istatistikleri. |
| **Sezon Tahmini** | 2026-27 sezonunun 10.000 simülasyonu: puan durumu, play-in, playoff eşleşmeleri ve şampiyonluk olasılıkları. |

<details>
<summary><b>Diğer sekmelerin ekran görüntüleri</b></summary>

**Oyuncu Tahmini**

![Oyuncu Tahmini sekmesi](assets/screenshots/player.png)

**Takım Analizi**

![Takım Analizi sekmesi](assets/screenshots/teams.png)

**Benzer Oyuncular**

![Benzer Oyuncular sekmesi](assets/screenshots/archetypes.png)

**Maç Merkezi**

![Maç Merkezi sekmesi](assets/screenshots/games.png)

**Sezon Tahmini**

![Sezon Tahmini sekmesi](assets/screenshots/season.png)

</details>

## Kurulum

Gerekenler: Python 3.12, [Git](https://git-scm.com) ve [Git LFS](https://git-lfs.com).

Büyük veri dosyaları Git LFS'te tutulur ve toplamı yaklaşık 2 GB'tır. Aşağıdaki komutlar yalnızca uygulamanın ihtiyaç duyduğu LFS dosyalarını indirir.

**1. Repoyu klonlayın** (macOS, Linux veya Git Bash):

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Data0726-nba/NBA-Dataset-Analysis-1947---Today-.git
cd NBA-Dataset-Analysis-1947---Today-
git lfs pull --include="data/app_ready/*,data/Games_join_TeamStatistics.parquet"
```

**2. Sanal ortam oluşturup uygulamayı başlatın:**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Uygulama `http://localhost:8501` adresinde açılır.

Notebook'ları çalıştırmak veya veriyi güncellemek için bütün dosyaları indirin: `git lfs pull`

## Modeller

İki model de 2022-23 sezonuna kadarki maçlarla eğitildi, 2023-24 ve sonrasındaki maçlarla test edildi. Özellikler yalnızca tahmin edilen maçtan önceki bilgileri kullanır.

### Maç kazananı

Kalibre edilmiş lojistik regresyon. Elo, hücum ve savunma verimliliği, galibiyet yüzdesi, son 5 maç formu ve dinlenme farkını kullanır.

| Test sonucu (4.528 maç) | Doğruluk | ROC AUC | Log loss |
|---|---:|---:|---:|
| Her zaman ev sahibi kazanır | %54,6 | 0,500 | 0,693 |
| Yalnızca Elo | %64,8 | 0,708 | 0,624 |
| Model | %66,0 | 0,718 | 0,615 |
| **Model + güncel saha avantajı (uygulamadaki)** | **%66,0** | **0,718** | **0,612** |

Log loss, olasılıkların ne kadar isabetli olduğunu ölçer; düşük olan daha iyidir.

- **Neden lojistik regresyon?** XGBoost, Random Forest, karar ağacı ve yapay sinir ağı da denendi. 2020-23 doğrulama sezonlarında en düşük log loss lojistik regresyondaydı.
- **Güncel saha avantajı:** Ev sahibi takımlar, modelin eğitildiği yıllardaki kadar sık kazanmıyor. Olasılıklar bu yüzden son 2.600 maça göre düzeltilir. Düzeltme her veri güncellemesinde yeniden hesaplanır.

### Oyuncu performansı

Sayı, ribaund ve asist için ayrı XGBoost modelleri. Oyuncunun formu, süresi, rakip savunması ve takımdaki eksikler dahil 52 özellik kullanır.

| Ortalama mutlak hata (MAE) | Sayı | Ribaund | Asist |
|---|---:|---:|---:|
| Son 5 maç ortalaması (baseline) | 4,78 | 1,99 | 1,40 |
| Ridge | 4,41 | 1,85 | 1,31 |
| Random Forest | 4,43 | 1,85 | 1,31 |
| LSTM | 4,65 | 1,99 | 1,38 |
| GRU | 4,68 | 2,03 | 1,41 |
| **XGBoost (uygulamadaki)** | **4,35** | **1,81** | **1,27** |

En büyük iyileşme kadro bilgisinden geldi: oyuncunun ilk beşte olup olmadığı ve hangi önemli takım arkadaşlarının oynamadığı.

### Sezon simülasyonu

Kalan maçlar, maç modelinin olasılıklarıyla 10.000 kez oynatılır. Her sonuç, takımların sonraki maçlardaki değerlerini günceller.

Yöntem, geçmiş üç sezonun 24 Aralık tarihindeki verileriyle sınandı:

| Sezon | Takım başına galibiyet hatası | Doğru bilinen playoff takımı | Gerçek şampiyonun modeldeki sırası |
|---|---:|---:|---:|
| 2023-24 | 4,2 | 13 / 16 | 1 |
| 2024-25 | 4,7 | 14 / 16 | 2 |
| 2025-26 | 5,1 | 14 / 16 | 3 |

### Oyun tarzları ve benzer oyuncular

- **Takımlar:** 805 takım-sezon, PCA ve K-Means ile üç oyun tarzına ayrıldı: *Tempo & Üçlük*, *Pota Altı* ve *Savunma Odaklı*.
- **Oyuncular:** En az 500 dakika oynanan 9.069 oyuncu-sezon beş arketipe ayrıldı. Benzerlik, 36 dakikaya göre istatistiklerden PCA veya autoencoder ile hesaplanır. Maç başına süre de hesaba katılır.

### Bilinen sınırlar

- Maç modeli ve sezon simülasyonu sakatlıkları ve takasları hesaba katmaz.
- Oyuncu tahminindeki aralık, tahmin ± ortalama hatadır. Test maçlarında gerçek değer bu aralığa %56-60 oranında girdi.
- 2021-22 sezonunun bazı istatistikleri hatalı olduğu için bu sezon oyun tarzı haritasında yer almaz.
- Farklı sezonların takımları arasındaki maçlar varsayımsaldır. Sonuç, takımların kendi dönemlerindeki rakiplerine üstünlüğünü karşılaştırır.

## Veriden öne çıkanlar

- **Saha avantajı azaldı.** Ev sahipleri 2000'li yıllarda maçların yaklaşık %60'ını kazanıyordu. 2019-20'den beri bu oran çoğu sezonda %55 civarında.
- **Seyircisiz playofflarda avantaj kayboldu.** 2020 Bubble playofflarında ev sahibi sayılan takımlar maçların %48,7'sini kazandı. Diğer playofflarda bu oran %63,2.
- **Oyun hızlandı ve dışarı taşındı.** Üçlüklerin tüm şutlardaki payı 2000-01'de %17'ydi, 2025-26'da %41. Takımların maç başına sayısı da 94,7'den 115,1'e çıktı.
- **Tek maç yanıltıcı.** Bir oyuncunun sayısını tahmin etmede son 5 maçın ortalaması (korelasyon 0,70), son maçından (0,58) daha iyi bir gösterge.
- **Tek bir "kazanan tarz" yok.** Üç oyun tarzının ortalama galibiyet oranları birbirine çok yakın: %48,7 ile %49,8 arasında.

## Veriyi güncelleme

Veri, Kaggle'daki [Historical NBA Data and Player Box Scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) setinden gelir (CC0: Public Domain). API anahtarı gerekmez.

```bash
git lfs pull
pip install kagglehub nbformat nbclient ipykernel matplotlib
python src/refresh_data.py
```

Betik yeni dosyaları indirip kontrol eder, temizleme ve özellik notebook'larını çalıştırır, ardından `data/app_ready/` tablolarını yeniler. İndirilen dosyalarda sütunlar değişmişse veya veri eksilmişse mevcut veriye dokunmadan durur.

| Komut | Ne yapar? |
|---|---|
| `python src/refresh_data.py --skip-download` | İndirme yapmadan, `data/` içindeki dosyalarla her şeyi yeniler |
| `python src/refresh_data.py --all-files` | Yalnızca analiz notebook'larının kullandığı dosyaları da indirir |
| `python src/build_app_data.py` | Yalnızca uygulama tablolarını yeniler |
| `python src/build_app_data.py season` | Yalnızca sezon simülasyonunu yeniler |
| `python src/season_sim_backtest.py` | Sezon simülasyonunun geçmiş sezon testini yeniler |

Bu komutlar modelleri yeniden eğitmez, takım ve oyuncu kümelerini de yeniden hesaplamaz. Bunun için aşağıdaki notebook'ları çalıştırın.

## Proje yapısı

```text
├── app.py                     Streamlit arayüzü
├── requirements.txt           Uygulamanın bağımlılıkları
├── assets/                    Logo, ikonlar ve ekran görüntüleri
├── models/                    Eğitilmiş modeller
├── data/                      Ham ve temizlenmiş veri
│   └── app_ready/             Uygulamanın okuduğu küçük tablolar
├── docs/                      Proje sunumu
└── src/
    ├── app_core.py            Veri erişimi ve tahminler
    ├── mod_a_features.py      Maç modelinin özellikleri
    ├── mod_b_features.py      Oyuncu modelinin özellikleri
    ├── season_sim.py          Sezon simülasyonu
    ├── season_sim_backtest.py Simülasyonun geçmiş sezon testi
    ├── build_app_data.py      app_ready tablolarını üretir
    ├── refresh_data.py        Veriyi baştan sona günceller
    ├── i18n.py, locales/      Dil desteği ve çeviriler
    └── *.ipynb                Temizleme, analiz ve model eğitimi
```

Başlıca notebook'lar:

| Notebook | Konu |
|---|---|
| `feature_eng_mod_a`, `models_mod_a` | Maç modelinin özellikleri ve eğitimi |
| `features_mod_b`, `models_mod_b` | Oyuncu modelinin özellikleri ve eğitimi |
| `Players_join` | Oyuncu arketipleri: PCA, autoencoder ve kümeleme |
| `team_trends_b2b_scoring` | Takım trendleri, art arda maçlar ve oyun tarzı kümeleri |
| `Rest_Days_Bubble_YearbyYear` | Dinlenme, Bubble ve saha avantajı analizi |
| `player_performance` | Oyuncu performansının keşifsel analizi |

Notebook'lar `src/` klasöründen çalıştırılmalıdır. Uygulamanın bağımlılıklarına ek olarak bazıları `matplotlib`, `scipy`, `statsmodels`, `shap` ve `torch` ister.

## Yeni dil ekleme

[src/i18n.py](src/i18n.py) içindeki `LANGUAGES` ve `FORMATS` sözlüklerine dili ekleyin, çevirileri `src/locales/<kod>.json` dosyasına yazın. Çevirisi olmayan metinler Türkçe görünür.

## Ekip

Esra Cantürk · Gökberk Ozan · Mustafa Can · Seren Kayran Erbaş
