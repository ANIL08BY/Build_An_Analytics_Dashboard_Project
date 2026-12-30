# 📊 Build An Analytics Dashboard Project

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-build-an-analytics-dashboard-project.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/Build_An_Analytics_Dashboard_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Build_An_Analytics_Dashboard_Project)

Uçtan uca veri keşfi (EDA), özellik mühendisliği, grafiksel aykırı değer analizi, etkileşimli iş zekası (BI) görselleştirmeleri ve makine öğrenmesi destekli analitik öngörüleri tek bir panelde birleştiren **Etkileşimli Analitik Dashboard** uygulamasıdır. Eğitilen model ve ön işleme nesneleri **Hugging Face Model Hub** üzerinden dinamik olarak çekilerek **Streamlit Cloud** üzerinde canlı olarak sunulmaktadır.

---

## 🔗 Canlı Bağlantılar

- **🚀 Canlı Uygulama (Streamlit):** [https://anil-build-an-analytics-dashboard-project.streamlit.app/](https://anil-build-an-analytics-dashboard-project.streamlit.app/)
- **🤗 Model Deposu (Hugging Face):** [https://huggingface.co/Anl08By/Build_An_Analytics_Dashboard_Project/tree/main](https://huggingface.co/Anl08By/Build_An_Analytics_Dashboard_Project/tree/main)
- **💻 Kaynak Kodları (GitHub):** [https://github.com/ANIL08BY/Build_An_Analytics_Dashboard_Project](https://github.com/ANIL08BY/Build_An_Analytics_Dashboard_Project)

---

## 🎯 Projenin Amacı ve Öne Çıkan Özellikler

- **Yönetici KPI Kartları:** Toplam ciro, kâr marjı, sipariş hacmi ve ortalama sepet tutarı gibi temel performans göstergelerinin anlık takibi.
- **Çok Boyutlu Filtreleme ve Görselleştirme:** Zaman serisi trendleri, kategori/bölge kırılımları ve dağılım grafiklerinin dinamik filtrelerle incelenmesi.
- **Veri Ön İşleme & Aykırı Değer Yönetimi:** Eksik verilerin temizlenmesi, kutu grafikleri (boxplot) ve IQR/yüzdelik sınırlarıyla uç değerlerin baskılanması ve özellik ölçeklendirme.
- **Makine Öğrenmesi Entegrasyonu:** Hugging Face Hub'da barındırılan kaydedilmiş ön işleme ve tahmin/segmentasyon modellerinin canlı arayüzde gerçek zamanlı çıkarım (inference) yapması.

---

## 🛠️ Kullanılan Teknolojiler

- **Dil:** Python 3.12
- **Veri İşleme & Analiz:** `pandas`, `numpy`
- **Görselleştirme:** `matplotlib`, `seaborn`, `plotly`
- **Makine Öğrenmesi & MLOps:** `scikit-learn`, `joblib`, `huggingface_hub`
- **Web Arayüzü & Dağıtım:** `streamlit` (Streamlit Cloud)

---

## 📂 Proje Dizin Yapısı

```text
Build_An_Analytics_Dashboard_Project/
├── Build_An_Analytics_Dashboard_Project_Solution.ipynb   # EDA, özellik mühendisliği ve model eğitim notebook'u
├── app.py                                                # Hugging Face entegreli Streamlit dashboard uygulaması
├── requirements.txt                                      # Gerekli Python kütüphaneleri
├── .gitignore                                            # Git takip dışı bırakılan dosyalar
└── README.md                                             # Proje dokümantasyonu
```

---

## ⚙️ Yerel Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz:

```bash
# 1. Repoyu klonlayın
git clone [https://github.com/ANIL08BY/Build_An_Analytics_Dashboard_Project.git](https://github.com/ANIL08BY/Build_An_Analytics_Dashboard_Project.git)
cd Build_An_Analytics_Dashboard_Project

# 2. Gerekli bağımlılıkları yükleyin
pip install -r requirements.txt

# 3. Streamlit uygulamasını başlatın
streamlit run app.py
```

---

## 👤 Geliştirici

**Anıl Bilgehan YÜZGEÇ**

- **GitHub:** [@ANIL08BY](https://github.com/ANIL08BY)
- **Hugging Face:** [@Anl08By](https://huggingface.co/Anl08By)
