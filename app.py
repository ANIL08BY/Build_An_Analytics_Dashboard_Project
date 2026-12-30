import os
import glob
import datetime as dt
import joblib
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from huggingface_hub import hf_hub_download, list_repo_files
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="E-Commerce Analytics & RFM Dashboard",
    page_icon="📊",
    layout="wide"
)

REPO_ID = "Anl08By/Build_An_Analytics_Dashboard_Project"

CLUSTER_LABELS = {
    0: "Yeni ve Potansiyel Müşteriler (Cluster 0 - Düşük Recency)",
    1: "Şampiyonlar / Sadık ve Yüksek Değerli Müşteriler - VIP (Cluster 1)",
    2: "Kayıp / Uykudaki Müşteriler - Churned / Hibernating (Cluster 2)"
}


def en_sik_deger(seri):
    return seri.mode()[0]


def rfm_grup_ata(tutar):
    if tutar >= 1200:
        return "Yuksek Harcama"
    elif tutar >= 600:
        return "Orta Harcama"
    return "Dusuk Harcama"


def clip_iqr(df_in, col):
    q1 = df_in[col].quantile(0.05)
    q3 = df_in[col].quantile(0.95)
    iqr = q3 - q1
    return np.clip(df_in[col], q1 - 1.5 * iqr, q3 + 1.5 * iqr)


@st.cache_data
def load_transaction_data():
    dataset_path = kagglehub.dataset_download("akash1vishwakarma/rfm-dataset")
    csv_file = glob.glob(os.path.join(dataset_path, "*.csv"))[0]
    df = pd.read_csv(csv_file)

    df = df.dropna(subset=["CustomerID", "PurchaseDate", "TransactionAmount"]).copy()
    df["PurchaseDate"] = pd.to_datetime(df["PurchaseDate"])
    df["ProductInformation"] = df["ProductInformation"].fillna(df["ProductInformation"].mode()[0])
    df["Location"] = df["Location"].fillna(df["Location"].mode()[0])
    df["PurchaseMonth"] = df["PurchaseDate"].dt.to_period("M").astype(str)
    df["DayOfWeek"] = df["PurchaseDate"].dt.day_name()
    return df


def build_rfm_from_df(df):
    analysis_date = df["PurchaseDate"].max() + dt.timedelta(days=1)
    rfm_df = df.groupby("CustomerID").agg({
        "PurchaseDate": "max",
        "OrderID": "nunique",
        "TransactionAmount": "sum",
        "ProductInformation": "nunique",
        "Location": en_sik_deger
    }).reset_index()

    fav_prod_map = df.groupby("CustomerID")["ProductInformation"].agg(en_sik_deger)
    rfm_df["Fav_Product"] = rfm_df["CustomerID"].map(fav_prod_map)
    rfm_df.rename(columns={
        "PurchaseDate": "Recency",
        "OrderID": "Frequency",
        "TransactionAmount": "Monetary",
        "ProductInformation": "Unique_Products",
        "Location": "Fav_Location"
    }, inplace=True)

    rfm_df["Recency"] = (analysis_date - rfm_df["Recency"]).dt.days
    rfm_df["Avg_Order_Value"] = rfm_df["Monetary"] / rfm_df["Frequency"]
    rfm_df["Spend_Group"] = rfm_df["Monetary"].map(rfm_grup_ata)

    for col in ["Recency", "Frequency", "Monetary", "Unique_Products", "Avg_Order_Value"]:
        rfm_df[col] = clip_iqr(rfm_df, col)

    return rfm_df


@st.cache_resource
def load_artifacts(df):
    scaler = None
    pca = None
    kmeans = None
    rfm_saved = None

    try:
        files = list_repo_files(REPO_ID)

        def download_match(keyword):
            matches = [f for f in files if keyword in f.lower() and f.endswith((".pkl", ".joblib"))]
            if matches:
                return joblib.load(hf_hub_download(repo_id=REPO_ID, filename=matches[0]))
            return None

        scaler = download_match("minmax_scaler")
        pca = download_match("pca")
        kmeans = download_match("kmeans_model")
        rfm_saved = download_match("rfm_dashboard_table")
    except Exception:
        pass

    rfm_base = build_rfm_from_df(df) if rfm_saved is None else rfm_saved.copy()
    x_features = rfm_base[["Recency", "Frequency", "Monetary"]].copy()

    if scaler is None:
        scaler = MinMaxScaler()
        x_scaled = scaler.fit_transform(x_features)
    else:
        x_scaled = scaler.transform(x_features)

    if kmeans is None:
        kmeans = KMeans(n_clusters=3, random_state=42).fit(x_scaled)

    if pca is None:
        pca = PCA(n_components=2).fit(x_scaled)

    rfm_base["Cluster"] = kmeans.predict(x_scaled)
    rfm_base["Segment_Adi"] = rfm_base["Cluster"].map(CLUSTER_LABELS)

    return scaler, pca, kmeans, rfm_base


df = load_transaction_data()
scaler, pca, kmeans, rfm = load_artifacts(df)

st.title("📊 E-Ticaret Analitik Gösterge Paneli ve RFM Segmentasyonu")
st.markdown(
    "Perakende ve e-ticaret işlem kayıtlarından türetilen **Yönetici Gösterge Paneli (Executive Analytics Dashboard)**, "
    "**RFM Analizi** ve **KMeans Müşteri Kümeleme** uygulaması."
)

st.sidebar.header("🔎 Gösterge Paneli Filtreleri")
selected_locations = st.sidebar.multiselect(
    "Lokasyon Seçin:",
    options=sorted(df["Location"].unique()),
    default=sorted(df["Location"].unique())
)
selected_products = st.sidebar.multiselect(
    "Ürün Kategorisi Seçin:",
    options=sorted(df["ProductInformation"].unique()),
    default=sorted(df["ProductInformation"].unique())
)

filtered_df = df[
    df["Location"].isin(selected_locations) &
    df["ProductInformation"].isin(selected_products)
].copy()

if filtered_df.empty:
    st.warning("Seçilen filtrelere uygun işlem kaydı bulunamadı. Lütfen sol menüden en az bir lokasyon ve ürün seçin.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Toplam Satış Geliri", f"${filtered_df['TransactionAmount'].sum():,.2f}")
k2.metric("Toplam Sipariş Sayısı", f"{filtered_df['OrderID'].nunique():,}")
k3.metric("Tekil Müşteri Sayısı", f"{filtered_df['CustomerID'].nunique():,}")
k4.metric("Ortalama Sepet Tutarı (AOV)", f"${filtered_df['TransactionAmount'].mean():,.2f}")

tab1, tab2, tab3 = st.tabs([
    "📈 Yönetici Gösterge Paneli",
    "👥 RFM Kümeleme ve PCA Analizi",
    "🎯 Canlı Müşteri Segment Tahmini"
])

with tab1:
    c1, c2 = st.columns(2)
    prod_rev = filtered_df.groupby("ProductInformation")["TransactionAmount"].sum().sort_values(ascending=False)
    loc_rev = filtered_df.groupby("Location")["TransactionAmount"].sum().sort_values(ascending=False)

    with c1:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.bar(prod_rev.index, prod_rev.values, color="teal", width=0.5)
        ax1.set_title("Ürün Kategorilerine Göre Toplam Gelir")
        ax1.set_ylabel("Toplam Gelir ($)")
        st.pyplot(fig1)

    with c2:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.bar(loc_rev.index, loc_rev.values, color="coral", width=0.5)
        ax2.set_title("Lokasyonlara Göre Toplam Gelir")
        ax2.set_ylabel("Toplam Gelir ($)")
        st.pyplot(fig2)

    daily_sales = filtered_df.groupby("PurchaseDate")["TransactionAmount"].sum()
    rolling_sales = daily_sales.rolling(7, min_periods=1).mean()

    fig3, ax3 = plt.subplots(figsize=(13, 4.5))
    ax3.scatter(daily_sales.index, daily_sales.values, color="royalblue", alpha=0.5, s=40, label="Günlük Ciro")
    ax3.plot(rolling_sales.index, rolling_sales.values, color="darkgreen", linewidth=2.5, linestyle="--", label="7 Günlük Hareketli Ortalama")
    ax3.set_title("Günlük Satış Geliri ve 7 Günlük Hareketli Trend")
    ax3.set_xlabel("Tarih")
    ax3.set_ylabel("Satış Tutarı ($)")
    ax3.legend()
    st.pyplot(fig3)

    c3, c4 = st.columns(2)
    with c3:
        pivot_loc_prod = filtered_df.pivot_table(
            index="Location",
            columns="ProductInformation",
            values="TransactionAmount",
            aggfunc="sum"
        ).fillna(0)
        fig4, ax4 = plt.subplots(figsize=(6, 4.2))
        sns.heatmap(pivot_loc_prod, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax4)
        ax4.set_title("Lokasyon x Ürün Gelir Yoğunluğu Isı Haritası")
        st.pyplot(fig4)

    with c4:
        cum_rev = daily_sales.cumsum()
        fig5, ax5 = plt.subplots(figsize=(6, 4.2))
        ax5.plot(cum_rev.index, cum_rev.values, color="navy", linewidth=2.2)
        ax5.fill_between(cum_rev.index, cum_rev.values, color="skyblue", alpha=0.3)
        ax5.set_title("Kümülatif Gelir Büyüme Eğrisi")
        ax5.set_ylabel("Kümülatif Ciro ($)")
        ax5.tick_params(axis="x", rotation=25)
        st.pyplot(fig5)

with tab2:
    st.subheader("KMeans (k = 3) Müşteri Segment Profil Tablosu")
    segment_summary = rfm.groupby(["Cluster", "Segment_Adi"]).agg(
        Musteri_Sayisi=("CustomerID", "count"),
        Ortalama_Recency=("Recency", "mean"),
        Ortalama_Frequency=("Frequency", "mean"),
        Ortalama_Monetary=("Monetary", "mean"),
        Ortalama_Sepet_AOV=("Avg_Order_Value", "mean")
    ).round(2).reset_index()
    st.dataframe(segment_summary, use_container_width=True)

    x_scaled_all = scaler.transform(rfm[["Recency", "Frequency", "Monetary"]])
    pca_coords = pca.transform(x_scaled_all)
    pca_df = pd.DataFrame(pca_coords, columns=["PCA1", "PCA2"])
    pca_df["Segment"] = rfm["Segment_Adi"].values

    p1, p2 = st.columns(2)
    with p1:
        fig6, ax6 = plt.subplots(figsize=(6.5, 4.5))
        sns.scatterplot(data=rfm, x="Recency", y="Monetary", hue="Segment_Adi", palette="viridis", ax=ax6)
        ax6.set_title("Recency vs Monetary Müşteri Segment Dağılımı")
        ax6.legend(fontsize=7, loc="best")
        st.pyplot(fig6)

    with p2:
        fig7, ax7 = plt.subplots(figsize=(6.5, 4.5))
        sns.scatterplot(data=pca_df, x="PCA1", y="PCA2", hue="Segment", palette="viridis", ax=ax7)
        ax7.set_title("PCA (2B) Müşteri Segment Haritası")
        ax7.legend(fontsize=7, loc="best")
        st.pyplot(fig7)

with tab3:
    st.subheader("Yeni Müşteri İçin RFM Küme Tahmini")
    st.markdown("Müşterinin **Recency**, **Frequency** ve **Monetary** değerlerini girerek hangi segmente ait olduğunu tahmin edin:")

    in_c1, in_c2, in_c3 = st.columns(3)
    in_recency = in_c1.number_input("Recency (Son Alışverişten Geçen Gün)", min_value=1, max_value=365, value=15, step=1)
    in_frequency = in_c2.number_input("Frequency (Toplam Sipariş Sayısı)", min_value=1, max_value=20, value=2, step=1)
    in_monetary = in_c3.number_input("Monetary (Toplam Harcama Tutarı - $)", min_value=10.0, max_value=5000.0, value=850.0, step=25.0)

    if st.button("Müşteri Segmentini Tahmin Et", type="primary"):
        input_df = pd.DataFrame([[in_recency, in_frequency, in_monetary]], columns=["Recency", "Frequency", "Monetary"])
        pred_cluster = int(kmeans.predict(scaler.transform(input_df))[0])
        pred_label = CLUSTER_LABELS.get(pred_cluster, f"Cluster {pred_cluster}")

        st.success(f"Tahmin Edilen Müşteri Segmenti: **{pred_label}**")
        if pred_cluster == 1:
            st.info("💡 **Önerilen Aksiyon:** VIP sadakat programı, erken erişim fırsatları ve özel çapraz satış teklifleri sunulmalıdır.")
        elif pred_cluster == 0:
            st.info("💡 **Önerilen Aksiyon:** Müşteri henüz sıcak ve aktif; ikinci siparişe teşvik kuponu ile VIP segmente taşınmalıdır.")
        else:
            st.info("💡 **Önerilen Aksiyon:** Terk (churn) riski yüksek; geri kazanım (win-back) hatırlatma kampanyası kurgulanmalıdır.")