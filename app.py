import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# =====================================================
# 1. KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="Credit Card Customer Analytics",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

features = [
    "Avg_Credit_Limit",
    "Total_Credit_Cards",
    "Total_visits_bank",
    "Total_visits_online",
    "Total_calls_made"
]


# PALETTE PLUM + DUSTY LILAC

DARK_PLUM = "#51265F"
PLUM = "#71377E"
MEDIUM_PLUM = "#914D9E"
DUSTY_LILAC = "#B47BC0"
SOFT_LILAC = "#D8B9E0"
PALE_LILAC = "#F8F2FA"
WHITE = "#FFFFFF"
TEXT_COLOR = "#443348"
MUTED_TEXT = "#806D85"
BORDER_COLOR = "#EADDEC"

CLUSTER_PALETTE = [
    "#51265F",
    "#71377E",
    "#914D9E",
    "#B47BC0",
    "#D8B9E0",
    "#80518D",
    "#A66DB2",
    "#C99BD2"
]


# =====================================================
# 2. DESAIN APLIKASI
# TEMA: PLUM + DUSTY LILAC
# =====================================================

st.markdown("""
<style>

/* BACKGROUND UTAMA */
.stApp {
    background: linear-gradient(
        135deg,
        #FFFFFF 0%,
        #F8F2FA 55%,
        #F2E9F5 100%
    );
    color: #443348;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #51265F 0%,
        #71377E 55%,
        #914D9E 100%
    );
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] span {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
    background: #FFFFFF !important;
    color: #51265F !important;
    border-radius: 8px;
}

section[data-testid="stSidebar"] [data-testid="stNumberInput"] label,
section[data-testid="stSidebar"] [data-testid="stSlider"] label,
section[data-testid="stSidebar"] .stRadio label {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* HERO BERANDA */
.hero {
    background: linear-gradient(
        120deg,
        #51265F 0%,
        #71377E 50%,
        #A66DB2 100%
    );
    padding: 45px 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 10px 28px rgba(81, 38, 95, .18);
}

.hero h1 {
    color: #FFFFFF;
    font-size: 35px;
    font-weight: 800;
    line-height: 1.2;
}

.hero h3 {
    color: #EBD8F0;
    font-weight: 500;
}

.hero p {
    color: #F8F2FA;
    font-size: 15px;
}

/* JUDUL BAGIAN */
.section-title {
    color: #51265F;
    font-size: 23px;
    font-weight: 750;
    margin-top: 12px;
    margin-bottom: 15px;
}

/* KARTU INFORMASI */
.info-card {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #EADDEC;
    border-left: 5px solid #B47BC0;
    margin-bottom: 15px;
    min-height: 125px;
    box-shadow: 0 4px 14px rgba(81, 38, 95, .07);
}

.info-card h3 {
    color: #914D9E;
    font-size: 17px;
}

.info-card p {
    color: #806D85;
    font-size: 14px;
}

/* KARTU METRIK */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 17px;
    border-radius: 13px;
    border: 1px solid #EADDEC;
    box-shadow: 0 4px 14px rgba(81, 38, 95, .07);
}

div[data-testid="stMetric"] label {
    color: #806D85 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #51265F !important;
    font-weight: 750;
}

/* TOMBOL */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(
        90deg,
        #71377E,
        #A66DB2
    );
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 650;
    padding: 9px 18px;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #51265F;
    color: white;
    border: none;
}

/* TAB */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
}

.stTabs [data-baseweb="tab"] {
    background: #FFFFFF;
    border-radius: 8px;
    padding: 10px 16px;
    color: #51265F;
}

.stTabs [aria-selected="true"] {
    background: #D8B9E0 !important;
    color: #51265F !important;
}

/* INPUT DAN SELECTBOX */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 8px;
}

.stSelectbox label,
.stNumberInput label,
.stSlider label {
    color: #51265F;
    font-weight: 600;
}

/* TABEL */
div[data-testid="stDataFrame"] {
    border: 1px solid #EADDEC;
    border-radius: 10px;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #806D85;
    font-size: 13px;
    padding: 22px;
    border-top: 1px solid #EADDEC;
    margin-top: 35px;
}

/* GARIS PEMBATAS */
hr {
    border-color: #EADDEC;
}

/* PESAN INFORMASI */
div[data-testid="stAlert"] {
    background: #F8F2FA !important;
    border: 1px solid #D8B9E0 !important;
    border-left: 5px solid #71377E !important;
    color: #51265F !important;
    border-radius: 10px;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] div,
div[data-testid="stAlert"] span {
    color: #51265F !important;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MEMUAT DATA
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv("Credit Card Customer Data.csv")


try:
    df = load_data()

except FileNotFoundError:
    st.error(
        "File dataset tidak ditemukan. Pastikan "
        "\x27Credit Card Customer Data.csv\x27 berada dalam "
        "folder yang sama dengan file aplikasi."
    )
    st.stop()


missing_cols = [col for col in features if col not in df.columns]

if missing_cols:
    st.error(f"Kolom berikut tidak ditemukan: {missing_cols}")
    st.stop()

if len(df) < 8:
    st.error("Dataset harus memiliki minimal 8 baris.")
    st.stop()

if not all(pd.api.types.is_numeric_dtype(df[c]) for c in features):
    st.error("Seluruh fitur utama harus bertipe numerik.")
    st.stop()

if df[features].isnull().any().any():
    st.error("Terdapat missing value pada fitur utama.")
    st.stop()

if not np.isfinite(df[features].to_numpy(dtype=float)).all():
    st.error("Dataset mengandung nilai yang tidak valid.")
    st.stop()

if len(df[features].drop_duplicates()) < 8:
    st.error("Dataset membutuhkan minimal 8 kombinasi data berbeda.")
    st.stop()


# =====================================================
# 4. SIDEBAR
# =====================================================

st.sidebar.markdown("""
<div style="text-align:center; padding:18px 5px;">
    <div style="font-size:45px;">💳</div>
    <h2 style="color:white;">CREDIT ANALYTICS</h2>
    <p style="color:#EBD8F0; font-size:13px;">
        Customer Segmentation Dashboard
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

PAGES = [
    "🏠 Beranda",
    "📄 Tentang Dataset",
    "📊 Eksplorasi Data (EDA)",
    "⚖️ Preprocessing",
    "🧭 Reduksi Dimensi (PCA)",
    "🤖 Analisis Klaster",
    "🔮 Simulasi Nasabah",
    "📈 Visualisasi Pola",
    "📝 Kesimpulan & Saran"
]

if "page" not in st.session_state:
    st.session_state.page = "🏠 Beranda"


def _go_home():
    st.session_state.page = "🏠 Beranda"
    st.session_state.nav_radio = "🏠 Beranda"


if st.session_state.page != "🏠 Beranda":
    st.sidebar.button(
        "🏠 Kembali ke Beranda",
        on_click=_go_home,
        use_container_width=True,
        key="btn_home"
    )

page = st.sidebar.radio(
    "Navigasi Halaman",
    PAGES,
    key="nav_radio"
)
st.session_state.page = page

st.sidebar.divider()

st.sidebar.markdown("### ⚙️ KONFIGURASI MODEL")

k_val = st.sidebar.slider(
    "Jumlah Klaster (K)",
    min_value=2,
    max_value=8,
    value=3
)

random_seed = st.sidebar.number_input(
    "Random State",
    min_value=0,
    max_value=999,
    value=42,
    step=1
)

min_lim = int(df["Avg_Credit_Limit"].min())
max_lim = int(df["Avg_Credit_Limit"].max())

if min_lim == max_lim:
    limit_range = (min_lim, max_lim)
else:
    limit_range = st.sidebar.slider(
        "Batas Limit Kredit",
        min_value=min_lim,
        max_value=max_lim,
        value=(min_lim, max_lim),
        step=max(1, (max_lim - min_lim) // 1000)
    )

st.sidebar.divider()

st.sidebar.markdown("""
<div style="font-size:13px; color:#F8F2FA;">
    <b>UAS MACHINE LEARNING</b><br>
    Kelompok 1<br><br>
    Shofi Nadhifah Chelsea<br>
    Efriza Rifky Saputra<br>
    Galang Prayogo
</div>
""", unsafe_allow_html=True)


# =====================================================
# 5. PEMBENTUKAN MODEL K-MEANS
# =====================================================

@st.cache_data
def fit_model(data, columns, k, seed):

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[columns])

    model = KMeans(
        n_clusters=k,
        random_state=seed,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    sil = silhouette_score(X_scaled, labels)

    pca = PCA(n_components=2, random_state=seed)
    pca_coords = pca.fit_transform(X_scaled)

    explained_var = pca.explained_variance_ratio_
    loadings = pd.DataFrame(
        pca.components_.T,
        index=columns,
        columns=["PC1", "PC2"]
    )

    k_range = range(2, 9)
    evaluation = []

    for current_k in k_range:

        temp_model = KMeans(
            n_clusters=current_k,
            random_state=seed,
            n_init=10
        )

        temp_labels = temp_model.fit_predict(X_scaled)

        evaluation.append({
            "Jumlah Klaster": current_k,
            "Silhouette Score": round(
                silhouette_score(X_scaled, temp_labels), 4
            ),
            "Inertia (WCSS)": round(temp_model.inertia_, 2)
        })

    eval_df = pd.DataFrame(evaluation)

    scaled_df = pd.DataFrame(X_scaled, columns=columns)

    return (
        scaler,
        model,
        labels,
        sil,
        pca_coords,
        explained_var,
        loadings,
        eval_df,
        scaled_df
    )


(
    scaler,
    model,
    labels,
    sil_score,
    pca_coords,
    explained_var,
    pca_loadings,
    eval_df,
    df_scaled
) = fit_model(
    df,
    features,
    k_val,
    int(random_seed)
)


# =====================================================
# 6. PERSIAPAN HASIL KLASTER
# =====================================================

df_full = df.copy()

df_full["Cluster"] = labels
df_full["PCA_1"] = pca_coords[:, 0]
df_full["PCA_2"] = pca_coords[:, 1]

df_filtered = df_full[
    (df_full["Avg_Credit_Limit"] >= limit_range[0])
    & (df_full["Avg_Credit_Limit"] <= limit_range[1])
]

profile = df_full.groupby("Cluster")[features].mean().round(2)

cluster_counts = df_full["Cluster"].value_counts().sort_index()


# =====================================================
# 7. FUNGSI GRAFIK & KOTAK INFORMASI
# =====================================================

def chart_style(ax, title):

    ax.set_title(
        title,
        fontsize=12,
        fontweight="bold",
        color=DARK_PLUM,
        pad=14
    )

    ax.set_facecolor("#FFFFFF")
    ax.grid(
        axis="y",
        alpha=0.3,
        color=SOFT_LILAC
    )
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED_TEXT)
    ax.xaxis.label.set_color(DARK_PLUM)
    ax.yaxis.label.set_color(DARK_PLUM)

    for spine in ax.spines.values():
        spine.set_color(BORDER_COLOR)


def _box_html(text, bg="#F8F2FA", border="#D8B9E0", accent="#71377E", fg="#51265F"):
    rendered = str(text).replace("\n", "<br>")
    return (
        f'<div style="background:{bg}; border:1px solid {border}; border-left:5px solid {accent}; '
        f'border-radius:10px; padding:14px 18px; color:{fg}; font-size:14px; margin:8px 0;">'
        f'{rendered}</div>'
    )


# =====================================================
# HALAMAN 1: BERANDA
# =====================================================

if page == "🏠 Beranda":

    st.markdown("""
    <div class="hero">
        <p style="letter-spacing:3px; font-weight:600;">
            UAS MACHINE LEARNING | KELOMPOK 1
        </p>
        <h1>CREDIT CARD CUSTOMER SEGMENTATION</h1>
        <h3>Discover Customer Patterns with K-Means Clustering</h3>
        <p>
            Platform analisis untuk memahami karakteristik dan
            pola penggunaan kartu kredit melalui pengelompokan nasabah.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '''<div class="section-title">Gambaran Umum Dataset</div>''',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Jumlah Nasabah", f"{len(df):,}")
    c2.metric("Jumlah Fitur", len(features))
    c3.metric("Jumlah Kelompok", k_val)
    c4.metric("Silhouette Score", f"{sil_score:.4f}")

    st.divider()

    left, right = st.columns([1.4, 1])

    with left:

        st.markdown("### Distribusi Kelompok Nasabah")

        fig, ax = plt.subplots(figsize=(8, 4))

        sns.barplot(
            x=cluster_counts.index.astype(str),
            y=cluster_counts.values,
            hue=cluster_counts.index.astype(str),
            palette=CLUSTER_PALETTE,
            legend=False,
            ax=ax
        )

        chart_style(ax, "Sebaran Data Berdasarkan Kelompok")
        ax.set_xlabel("Kelompok")
        ax.set_ylabel("Jumlah Nasabah")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:

        st.markdown("### Informasi Analisis")

        st.markdown("""
        <div class="info-card">
            <h3>🤖 Metode Pengelompokan</h3>
            <p>K-Means Clustering untuk membagi nasabah berdasarkan kemiripan karakteristik.</p>
        </div>

        <div class="info-card">
            <h3>📐 Pengolahan Fitur</h3>
            <p>StandardScaler digunakan untuk menyamakan skala data.</p>
        </div>

        <div class="info-card">
            <h3>📊 Reduksi Dimensi</h3>
            <p>PCA digunakan untuk membantu menampilkan pola klaster dalam dua dimensi.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Mengenal Proyek Ini")

    st.write("""
    Aplikasi ini dibuat untuk mengelompokkan nasabah kartu kredit
    berdasarkan beberapa karakteristik, seperti rata-rata limit kredit,
    jumlah kartu kredit, kunjungan ke bank, kunjungan online, dan
    jumlah panggilan.

    Melalui algoritma K-Means, data nasabah dibagi menjadi beberapa
    kelompok berdasarkan kemiripan karakteristik. Hasilnya dapat
    digunakan untuk membantu memahami pola penggunaan kartu kredit.
    """)

    st.divider()

    st.markdown("### Fasilitas Analisis")

    a, b = st.columns(2)

    with a:

        st.markdown("""
        <div class="info-card">
            <h3>📄 Tentang Dataset & EDA</h3>
            <p>Mempelajari latar belakang, struktur fitur, data mentah, statistik, dan outlier.</p>
        </div>

        <div class="info-card">
            <h3>⚖️ Preprocessing & PCA</h3>
            <p>Meninjau standardisasi fitur dan proyeksi dua komponen utama sebelum klasterisasi.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:

        st.markdown("""
        <div class="info-card">
            <h3>🤖 Analisis Klaster</h3>
            <p>Membandingkan hasil evaluasi (Silhouette & Elbow) dan karakteristik setiap kelompok.</p>
        </div>

        <div class="info-card">
            <h3>🔮 Simulasi Nasabah</h3>
            <p>Mencoba pengelompokan data nasabah baru menggunakan model yang terbentuk.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Tim Pengembang")

    a, b, c = st.columns(3)

    dev_card_style = (
        "background:#F8F2FA; padding:18px; border-radius:14px; "
        "border:1px solid #D8B9E0; border-left:5px solid #71377E; "
        "box-shadow:0 4px 14px rgba(81, 38, 95, .08); color:#51265F;"
    )

    a.markdown(
        f'<div style="{dev_card_style}"><b style="color:#51265F;">Shofi Nadhifah Chelsea</b><br><span style="color:#71377E; font-size:13px;">241011402959</span></div>',
        unsafe_allow_html=True
    )
    b.markdown(
        f'<div style="{dev_card_style}"><b style="color:#51265F;">Efriza Rifky Saputra</b><br><span style="color:#71377E; font-size:13px;">241011401211</span></div>',
        unsafe_allow_html=True
    )
    c.markdown(
        f'<div style="{dev_card_style}"><b style="color:#51265F;">Galang Prayogo</b><br><span style="color:#71377E; font-size:13px;">241011400802</span></div>',
        unsafe_allow_html=True
    )


# =====================================================
# HALAMAN 2: TENTANG DATASET
# =====================================================

elif page == "📄 Tentang Dataset":

    st.title("📄 Tentang Dataset")
    st.caption(
        "Latar belakang dataset, struktur fitur, data mentah, dan distribusi kelompok."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Latar Belakang",
        "Struktur Fitur",
        "Data Mentah",
        "Distribusi Kelompok"
    ])

    with tab1:
        st.subheader("Latar Belakang Dataset")
        st.write(
            "Dataset **Credit Card Customer Data** berisi data perilaku dan profil "
            "penggunaan kartu kredit nasabah untuk segmentasi berbasis *unsupervised learning* "
            "(K-Means Clustering)."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Baris", f"{len(df):,}")
        m2.metric("Total Kolom", f"{df.shape[1]}")
        m3.metric("Jumlah Fitur Utama", f"{len(features)}")
        m4.metric("Missing Value", f"{int(df.isnull().sum().sum())}")

        st.markdown(
            _box_html(
                "Kolom identitas (**Sl_No**, **Customer Key**) membedakan catatan nasabah, "
                "sedangkan 5 fitur numerik utama digunakan untuk standardisasi dan klasterisasi.",
                bg="#F8F2FA", border="#D8B9E0", accent="#71377E", fg="#51265F"
            ),
            unsafe_allow_html=True
        )

    with tab2:
        st.subheader("Struktur Fitur")
        st.write(
            "Lima fitur numerik utama merepresentasikan kapasitas kredit, kepemilikan kartu, "
            "dan kanal interaksi nasabah:"
        )

        struct_rows = [
            {"Kolom": "Sl_No", "Tipe": str(df["Sl_No"].dtype) if "Sl_No" in df.columns else "-", "Peran": "ID Baris", "Keterangan": "Nomor urut baris data."},
            {"Kolom": "Customer Key", "Tipe": str(df["Customer Key"].dtype) if "Customer Key" in df.columns else "-", "Peran": "ID Nasabah", "Keterangan": "Kode identitas unik nasabah."},
            {"Kolom": "Avg_Credit_Limit", "Tipe": str(df["Avg_Credit_Limit"].dtype), "Peran": "Fitur Utama", "Keterangan": "Rata-rata limit kredit nasabah."},
            {"Kolom": "Total_Credit_Cards", "Tipe": str(df["Total_Credit_Cards"].dtype), "Peran": "Fitur Utama", "Keterangan": "Jumlah kartu kredit yang dimiliki."},
            {"Kolom": "Total_visits_bank", "Tipe": str(df["Total_visits_bank"].dtype), "Peran": "Fitur Utama", "Keterangan": "Jumlah kunjungan ke kantor bank."},
            {"Kolom": "Total_visits_online", "Tipe": str(df["Total_visits_online"].dtype), "Peran": "Fitur Utama", "Keterangan": "Jumlah kunjungan secara online."},
            {"Kolom": "Total_calls_made", "Tipe": str(df["Total_calls_made"].dtype), "Peran": "Fitur Utama", "Keterangan": "Jumlah panggilan telepon yang dilakukan."},
            {"Kolom": "Cluster", "Tipe": "int64", "Peran": "Hasil Klaster", "Keterangan": "Kelompok hasil model K-Means aktif."}
        ]

        st.dataframe(
            pd.DataFrame(struct_rows),
            use_container_width=True,
            hide_index=True
        )

    with tab3:
        st.subheader("Data Mentah")
        raw_n = st.slider(
            "Jumlah baris data mentah",
            min_value=5,
            max_value=200,
            value=15,
            step=5,
            key="tentang_raw_n"
        )
        st.dataframe(
            df_full.head(raw_n),
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "⬇️ Unduh Data Mentah (CSV)",
            data=df_full.to_csv(index=False).encode("utf-8"),
            file_name="raw_credit_card_customer_data.csv",
            mime="text/csv"
        )

    with tab4:
        st.subheader("Distribusi Kelompok")
        dist_df = pd.DataFrame({
            "Kelompok": [f"Kelompok {i}" for i in cluster_counts.index],
            "Jumlah Nasabah": cluster_counts.values,
            "Persentase (%)": (cluster_counts.values / len(df_full) * 100).round(2)
        })

        left, right = st.columns([1.2, 1])
        with left:
            fig, ax = plt.subplots(figsize=(7, 3.8))
            sns.barplot(
                data=dist_df,
                x="Kelompok",
                y="Jumlah Nasabah",
                hue="Kelompok",
                palette=CLUSTER_PALETTE,
                legend=False,
                ax=ax
            )
            chart_style(ax, f"Distribusi Kelompok (K = {k_val})")
            ax.set_xlabel("Kelompok")
            ax.set_ylabel("Jumlah Nasabah")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with right:
            st.dataframe(dist_df, use_container_width=True, hide_index=True)


# =====================================================
# HALAMAN 3: EKSPLORASI DATA (EDA)
# =====================================================

elif page == "📊 Eksplorasi Data (EDA)":

    st.title("📊 Eksplorasi Data (EDA)")

    st.caption(
        "Mengenali struktur, kualitas, statistik, korelasi, dan outlier data nasabah."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Data Ditampilkan", len(df_filtered))
    c2.metric("Total Kolom", df.shape[1])
    c3.metric("Missing Value", int(df.isnull().sum().sum()))
    c4.metric("Data Duplikat", int(df.duplicated().sum()))

    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Pratinjau Dataset",
        "Kualitas Data",
        "Statistik Fitur",
        "Korelasi Fitur",
        "Pemeriksaan Outlier"
    ])

    with tab1:

        st.subheader("Daftar Data Nasabah")

        n_show = st.slider(
            "Jumlah baris yang ingin ditampilkan",
            5, 100, 10, 5,
            key="eda_n_show"
        )

        st.dataframe(
            df_filtered.head(n_show),
            use_container_width=True,
            hide_index=True
        )

        csv_bytes = df_filtered.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Unduh Hasil Data",
            data=csv_bytes,
            file_name="credit_card_customer_clustered.csv",
            mime="text/csv"
        )

    with tab2:

        left, right = st.columns(2)

        with left:

            st.markdown("#### Struktur Kolom")

            dtype_tbl = pd.DataFrame({
                "Nama Kolom": df.columns,
                "Tipe Data": df.dtypes.astype(str).values,
                "Jumlah Terisi": df.notnull().sum().values
            })

            st.dataframe(
                dtype_tbl,
                use_container_width=True,
                hide_index=True
            )

        with right:

            st.markdown("#### Pemeriksaan Nilai Kosong")

            null_tbl = pd.DataFrame({
                "Nama Kolom": df.columns,
                "Jumlah Kosong": df.isnull().sum().values
            })

            st.dataframe(
                null_tbl,
                use_container_width=True,
                hide_index=True
            )

            dup_key = (
                int(df["Customer Key"].duplicated().sum())
                if "Customer Key" in df.columns else 0
            )

            st.markdown(
                _box_html(
                    f"Duplikat baris: {df.duplicated().sum()} | "
                    f"Duplikat Customer Key: {dup_key}",
                    bg="#F8F2FA", border="#D8B9E0", accent="#71377E", fg="#51265F"
                ),
                unsafe_allow_html=True
            )

    with tab3:

        st.markdown("#### Ringkasan Statistik Setiap Fitur")

        st.dataframe(
            df_filtered[features].describe().T.round(2),
            use_container_width=True
        )

    with tab4:

        st.markdown("#### Matriks Korelasi Fitur Numerik")

        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        sns.heatmap(
            df_filtered[features].corr(),
            annot=True,
            cmap=sns.color_palette(
                ["#F8F2FA", "#D8B9E0", "#B47BC0", "#51265F"],
                as_cmap=True
            ),
            fmt=".2f",
            linewidths=0.5,
            ax=ax
        )
        ax.set_title("Korelasi Pearson Antar Fitur", fontweight="bold", color=DARK_PLUM)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tab5:

        st.markdown("#### Identifikasi Data Ekstrem")

        outlier_rows = []

        for col in features:

            q1 = df_filtered[col].quantile(0.25)
            q3 = df_filtered[col].quantile(0.75)
            iqr = q3 - q1

            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr

            count = int(
                (
                    (df_filtered[col] < low)
                    | (df_filtered[col] > high)
                ).sum()
            )

            outlier_rows.append({
                "Fitur": col,
                "Batas Bawah": round(low, 2),
                "Batas Atas": round(high, 2),
                "Jumlah Outlier": count
            })

        st.dataframe(
            pd.DataFrame(outlier_rows),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Pemeriksaan menggunakan metode Interquartile Range (IQR)."
        )


# =====================================================
# HALAMAN 4: PREPROCESSING
# =====================================================

elif page == "⚖️ Preprocessing":

    st.title("⚖️ Preprocessing Data")
    st.caption(
        "Validasi kualitas data dan standardisasi skala fitur menggunakan StandardScaler sebelum K-Means."
    )

    p1, p2, p3 = st.columns(3)
    p1.metric("Fitur Diskalakan", len(features))
    p2.metric("Rata-rata Setelah Scaling", "~ 0.00")
    p3.metric("Standar Deviasi Setelah Scaling", "~ 1.00")

    st.divider()

    tab1, tab2 = st.tabs([
        "Perbandingan Skala Fitur",
        "Cuplikan Data Terstandardisasi"
    ])

    with tab1:
        st.subheader("Statistik Sebelum vs Sesudah StandardScaler")

        before_stats = pd.DataFrame({
            "Mean Asli": df[features].mean().round(2),
            "Std Asli": df[features].std().round(2),
            "Mean Scaled": df_scaled[features].mean().round(4),
            "Std Scaled": df_scaled[features].std().round(4)
        })

        st.dataframe(before_stats, use_container_width=True)

        st.markdown(
            _box_html(
                "StandardScaler mengubah setiap fitur menjadi berpusat di rata-rata 0 "
                "dan simpangan baku 1 agar fitur berskala besar seperti Avg_Credit_Limit "
                "tidak mendominasi perhitungan jarak Euclidean pada K-Means.",
                bg="#F8F2FA", border="#D8B9E0", accent="#71377E", fg="#51265F"
            ),
            unsafe_allow_html=True
        )

    with tab2:
        st.subheader("Data Setelah StandardScaler")
        st.dataframe(
            df_scaled.head(15).round(4),
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# HALAMAN 5: REDUKSI DIMENSI (PCA)
# =====================================================

elif page == "🧭 Reduksi Dimensi (PCA)":

    st.title("🧭 Reduksi Dimensi (PCA)")
    st.caption(
        "Proyeksi fitur terstandardisasi ke 2 komponen utama untuk visualisasi sebaran klaster."
    )

    r1, r2, r3 = st.columns(3)
    r1.metric("Variansi PC1", f"{explained_var[0]*100:.2f}%")
    r2.metric("Variansi PC2", f"{explained_var[1]*100:.2f}%")
    r3.metric("Total Variansi (PC1 + PC2)", f"{explained_var.sum()*100:.2f}%")

    st.divider()

    left, right = st.columns([1.3, 1])

    with left:
        st.subheader("Sebaran Data pada Ruang PCA")
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        sns.scatterplot(
            data=df_full,
            x="PCA_1",
            y="PCA_2",
            hue="Cluster",
            palette=CLUSTER_PALETTE,
            s=55,
            ax=ax
        )
        chart_style(ax, "Proyeksi PCA 2 Dimensi Berdasarkan Klaster")
        ax.set_xlabel(f"PC1 ({explained_var[0]*100:.2f}%)")
        ax.set_ylabel(f"PC2 ({explained_var[1]*100:.2f}%)")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.subheader("Bobot Komponen (Loadings)")
        st.dataframe(pca_loadings.round(4), use_container_width=True)


# =====================================================
# HALAMAN 6: ANALISIS KLASTER
# =====================================================

elif page == "🤖 Analisis Klaster":

    st.title("🤖 Analisis Hasil Pengelompokan")

    st.caption(
        "Mengevaluasi kualitas model dan memahami perbedaan karakteristik setiap kelompok nasabah."
    )

    st.markdown("### Ringkasan Performa Model")

    m1, m2, m3 = st.columns(3)

    m1.metric("Jumlah Kelompok", k_val)
    m2.metric("Silhouette Score", f"{sil_score:.4f}")
    m3.metric("Inertia", f"{model.inertia_:,.2f}")

    st.divider()

    st.markdown("### Pengukuran Kualitas Clustering")

    left, right = st.columns(2)

    with left:

        st.markdown("#### 🎯 Silhouette Analysis")

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.lineplot(
            data=eval_df,
            x="Jumlah Klaster",
            y="Silhouette Score",
            marker="o",
            color=MEDIUM_PLUM,
            linewidth=2.5,
            ax=ax
        )

        ax.axvline(
            k_val,
            color=DUSTY_LILAC,
            linestyle="--",
            label=f"K aktif = {k_val}"
        )

        chart_style(ax, "Kualitas Pemisahan Kelompok")
        ax.set_xlabel("Jumlah Klaster")
        ax.set_ylabel("Silhouette Score")
        ax.legend()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.caption(
            "Nilai yang lebih mendekati 1 secara umum menunjukkan "
            "pemisahan kelompok yang lebih baik."
        )

    with right:

        st.markdown("#### 📉 Elbow Analysis")

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.lineplot(
            data=eval_df,
            x="Jumlah Klaster",
            y="Inertia (WCSS)",
            marker="o",
            color=DARK_PLUM,
            linewidth=2.5,
            ax=ax
        )

        ax.axvline(
            k_val,
            color=DUSTY_LILAC,
            linestyle="--",
            label=f"K aktif = {k_val}"
        )

        chart_style(ax, "Perubahan Nilai Inertia")
        ax.set_xlabel("Jumlah Klaster")
        ax.set_ylabel("Inertia (WCSS)")
        ax.legend()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.caption(
            "Titik siku dapat membantu menentukan jumlah klaster "
            "ketika penurunan inertia mulai melambat."
        )

    st.divider()

    st.markdown("### Perbandingan Hasil Pengujian")

    st.dataframe(
        eval_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Karakteristik Setiap Kelompok")

    profile_display = profile.copy()

    profile_display["Jumlah Nasabah"] = cluster_counts
    profile_display["Persentase (%)"] = (
        cluster_counts / len(df_full) * 100
    ).round(2)

    profile_display.index.name = "Kelompok"

    st.dataframe(
        profile_display,
        use_container_width=True
    )

    st.divider()

    st.markdown("### Komposisi Nasabah")

    left, right = st.columns([1.4, 1])

    with left:

        fig, ax = plt.subplots(figsize=(8, 4))

        sns.barplot(
            x=cluster_counts.index.astype(str),
            y=cluster_counts.values,
            hue=cluster_counts.index.astype(str),
            palette=CLUSTER_PALETTE,
            legend=False,
            ax=ax
        )

        chart_style(ax, "Jumlah Nasabah pada Setiap Kelompok")
        ax.set_xlabel("Kelompok")
        ax.set_ylabel("Jumlah Nasabah")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:

        largest = int(cluster_counts.idxmax())
        smallest = int(cluster_counts.idxmin())

        st.markdown(f"""
        <div class="info-card">
            <h3>Kelompok dengan Anggota Terbanyak</h3>
            <p>Kelompok {largest} memiliki {int(cluster_counts.max())}
            nasabah.</p>
        </div>

        <div class="info-card">
            <h3>Kelompok dengan Anggota Tersedikit</h3>
            <p>Kelompok {smallest} memiliki {int(cluster_counts.min())}
            nasabah.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Kesimpulan & Saran Analisis")

    left_conc, right_sugg = st.columns(2)

    with left_conc:
        st.markdown("#### 📌 Kesimpulan")
        st.markdown(
            _box_html(
                f"Model K-Means membagi {len(df_full):,} nasabah ke dalam "
                f"{k_val} kelompok dengan nilai Silhouette Score "
                f"{sil_score:.4f} dan inertia {model.inertia_:,.2f}. "
                f"Kelompok terbesar adalah Kelompok {int(cluster_counts.idxmax())} "
                f"({int(cluster_counts.max()):,} nasabah) dan kelompok terkecil "
                f"adalah Kelompok {int(cluster_counts.idxmin())} "
                f"({int(cluster_counts.min()):,} nasabah), dengan perbedaan pola "
                "pada limit kredit, jumlah kartu kredit, kunjungan bank, "
                "kunjungan online, dan panggilan.",
                bg="#F8F2FA", border="#D8B9E0", accent="#71377E", fg="#51265F"
            ),
            unsafe_allow_html=True
        )

    with right_sugg:
        st.markdown("#### 💡 Saran & Tindak Lanjut")
        st.markdown(
            _box_html(
                "1. Bandingkan nilai Silhouette Score dan Elbow (Inertia) pada beberapa nilai K "
                "untuk memastikan konfigurasi klaster paling optimal.\n"
                "2. Sesuaikan strategi komunikasi dan penawaran kartu kredit per kelompok "
                "(misalnya promo digital untuk nasabah aktif online atau pendampingan "
                "kanal layanan untuk nasabah dengan frekuensi panggilan/kunjungan tinggi).\n"
                "3. Lakukan evaluasi lanjutan dengan fitur transaksi tambahan apabila data "
                "aktual tersedia untuk memperkaya segmentasi.",
                bg="#EFE2F4", border="#C99BD2", accent="#51265F", fg="#51265F"
            ),
            unsafe_allow_html=True
        )


# =====================================================
# HALAMAN 7: SIMULASI NASABAH BARU (SATUAN & MASSAL)
# =====================================================

elif page == "🔮 Simulasi Nasabah":

    st.title("🔮 Simulasi Pengelompokan Nasabah")

    st.caption(
        "Uji pengelompokan satu nasabah secara langsung maupun banyak nasabah sekaligus "
        "menggunakan model K-Means aktif."
    )

    st.markdown(
        f"**Konfigurasi model:** K-Means | {k_val} kelompok | "
        f"Random State {int(random_seed)}"
    )

    sim_tab1, sim_tab2 = st.tabs([
        "Simulasi Satuan",
        "Simulasi Massal (CSV)"
    ])

    with sim_tab1:

        preset = st.selectbox(
            "Gunakan contoh profil nasabah",
            [
                "Input Manual",
                "Profil Limit Tinggi",
                "Profil Limit Menengah",
                "Profil Limit Rendah"
            ]
        )

        defaults = {
            "Input Manual": (35000, 4, 2, 2, 3),
            "Profil Limit Tinggi": (150000, 8, 1, 10, 1),
            "Profil Limit Menengah": (35000, 5, 3, 1, 2),
            "Profil Limit Rendah": (10000, 2, 1, 3, 7)
        }[preset]

        st.divider()

        with st.form("form_prediksi_baru"):

            st.markdown("### Data Karakteristik Nasabah")

            col_a, col_b = st.columns(2)

            with col_a:

                avg_limit = st.number_input(
                    "Rata-rata Limit Kredit",
                    min_value=0,
                    max_value=500000,
                    value=defaults[0],
                    step=1000
                )

                total_cards = st.number_input(
                    "Jumlah Kartu Kredit",
                    min_value=0,
                    max_value=20,
                    value=defaults[1]
                )

                visits_bank = st.number_input(
                    "Kunjungan ke Bank",
                    min_value=0,
                    max_value=20,
                    value=defaults[2]
                )

            with col_b:

                visits_online = st.number_input(
                    "Kunjungan Online",
                    min_value=0,
                    max_value=30,
                    value=defaults[3]
                )

                calls_made = st.number_input(
                    "Jumlah Panggilan",
                    min_value=0,
                    max_value=30,
                    value=defaults[4]
                )

            btn_pred = st.form_submit_button(
                "🔍 Proses Pengelompokan",
                use_container_width=True
            )

        if btn_pred:

            sample = np.array([[
                avg_limit,
                total_cards,
                visits_bank,
                visits_online,
                calls_made
            ]])

            sample_scaled = scaler.transform(sample)

            pred_c = int(model.predict(sample_scaled)[0])

            st.divider()

            st.markdown(
                _box_html(
                    f"Nasabah termasuk dalam Kelompok {pred_c}",
                    bg="#EFE2F4", border="#C99BD2", accent="#51265F", fg="#51265F"
                ),
                unsafe_allow_html=True
            )

            cluster_mean = (
                df_full[df_full["Cluster"] == pred_c][features]
                .mean()
                .round(2)
            )

            comp_df = pd.DataFrame({
                "Data yang Dimasukkan": [
                    avg_limit,
                    total_cards,
                    visits_bank,
                    visits_online,
                    calls_made
                ],
                "Rata-rata Kelompok": cluster_mean.values
            }, index=features)

            st.markdown("### Perbandingan Karakteristik")

            st.dataframe(
                comp_df,
                use_container_width=True
            )

            st.markdown("### Informasi Kelompok Hasil Prediksi")

            a, b = st.columns(2)

            a.metric(
                "Jumlah Anggota Kelompok",
                int(cluster_counts.loc[pred_c])
            )

            b.metric(
                "Proporsi dalam Dataset",
                f"{cluster_counts.loc[pred_c] / len(df_full) * 100:.2f}%"
            )

            st.caption(
                "Hasil ini merupakan prediksi pengelompokan berdasarkan "
                "pola yang dipelajari dari dataset."
            )

    with sim_tab2:

        sep_features = ", ".join(features)
        st.subheader("Simulasi Massal Banyak Nasabah")
        st.write(
            "Unggah file CSV yang memuat kolom fitur utama "
            f"({sep_features}) atau gunakan sampel uji cepat "
            "untuk memprediksi banyak nasabah sekaligus."
        )

        template_df = pd.DataFrame({
            "Avg_Credit_Limit": [155000, 36000, 11000, 95000, 28000],
            "Total_Credit_Cards": [8, 5, 2, 7, 4],
            "Total_visits_bank": [1, 3, 1, 0, 2],
            "Total_visits_online": [11, 1, 4, 8, 2],
            "Total_calls_made": [1, 2, 8, 2, 4]
        })

        st.download_button(
            "⬇️ Unduh Template CSV Simulasi Massal",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="template_simulasi_massal_nasabah.csv",
            mime="text/csv"
        )

        uploaded_batch = st.file_uploader(
            "Unggah file CSV nasabah",
            type=["csv"],
            key="batch_sim_uploader"
        )

        use_sample_batch = st.checkbox(
            "Gunakan data contoh simulasi massal (5 nasabah)",
            value=uploaded_batch is None
        )

        batch_df = None

        if uploaded_batch is not None:
            try:
                raw_batch = pd.read_csv(uploaded_batch)
                missing_batch = [c for c in features if c not in raw_batch.columns]
                if missing_batch:
                    st.error(
                        f"File CSV kurang memiliki kolom berikut: {missing_batch}"
                    )
                elif len(raw_batch) == 0:
                    st.error("File CSV kosong.")
                elif not all(pd.api.types.is_numeric_dtype(raw_batch[c]) for c in features):
                    st.error("Seluruh kolom fitur pada file CSV harus bertipe numerik.")
                elif raw_batch[features].isnull().any().any():
                    st.error("Terdapat nilai kosong (NaN) pada kolom fitur file CSV.")
                else:
                    batch_df = raw_batch.copy()
            except Exception as exc:
                st.error(f"Gagal membaca file CSV: {exc}")
        elif use_sample_batch:
            batch_df = template_df.copy()

        if batch_df is not None:
            batch_scaled = scaler.transform(batch_df[features])
            batch_preds = model.predict(batch_scaled).astype(int)

            batch_result = batch_df.copy()
            batch_result["Prediksi_Cluster"] = batch_preds
            batch_result["Label_Kelompok"] = [
                f"Kelompok {c}" for c in batch_preds
            ]

            st.divider()
            st.markdown("### Ringkasan Hasil Simulasi Massal")

            bm1, bm2, bm3 = st.columns(3)
            bm1.metric("Total Nasabah Diuji", f"{len(batch_result):,}")
            bm2.metric(
                "Kelompok Terbanyak di Uji",
                f"Kelompok {int(pd.Series(batch_preds).mode().iloc[0])}"
            )
            bm3.metric("Konfigurasi Model", f"K = {k_val}")

            left_b, right_b = st.columns([1.3, 1])

            with left_b:
                st.markdown("#### Tabel Hasil Prediksi Massal")
                st.dataframe(
                    batch_result,
                    use_container_width=True,
                    hide_index=True
                )

            with right_b:
                st.markdown("#### Sebaran Hasil Simulasi")
                batch_counts = (
                    pd.Series(batch_preds)
                    .value_counts()
                    .sort_index()
                )
                batch_sum_df = pd.DataFrame({
                    "Kelompok": [f"Kelompok {i}" for i in batch_counts.index],
                    "Jumlah Nasabah": batch_counts.values,
                    "Persentase (%)": (
                        batch_counts.values / len(batch_result) * 100
                    ).round(2)
                })
                st.dataframe(
                    batch_sum_df,
                    use_container_width=True,
                    hide_index=True
                )

                fig_b, ax_b = plt.subplots(figsize=(6.5, 3.6))
                sns.barplot(
                    data=batch_sum_df,
                    x="Kelompok",
                    y="Jumlah Nasabah",
                    hue="Kelompok",
                    palette=CLUSTER_PALETTE,
                    legend=False,
                    ax=ax_b
                )
                chart_style(ax_b, "Distribusi Prediksi Simulasi Massal")
                ax_b.set_xlabel("Kelompok")
                ax_b.set_ylabel("Jumlah Nasabah")
                st.pyplot(fig_b, use_container_width=True)
                plt.close(fig_b)

            st.download_button(
                "⬇️ Unduh Hasil Simulasi Massal (CSV)",
                data=batch_result.to_csv(index=False).encode("utf-8"),
                file_name="hasil_simulasi_massal_nasabah.csv",
                mime="text/csv"
            )


# =====================================================
# HALAMAN 8: VISUALISASI POLA
# =====================================================

elif page == "📈 Visualisasi Pola":

    st.title("📈 Visualisasi Pola Nasabah")

    st.caption(
        "Menampilkan distribusi fitur, hubungan antarvariabel, dan hasil pengelompokan."
    )

    feat_sel = st.selectbox(
        "Pilih karakteristik yang ingin diamati",
        features
    )

    scatter_y = st.selectbox(
        "Pilih fitur pembanding",
        features,
        index=1
    )

    tab1, tab2, tab3 = st.tabs([
        "Pola Distribusi",
        "Hubungan Antarfitur",
        "Pemetaan Kelompok"
    ])

    with tab1:

        left, right = st.columns(2)

        with left:

            fig, ax = plt.subplots(figsize=(7, 4))

            sns.histplot(
                df_filtered[feat_sel],
                kde=True,
                color=DUSTY_LILAC,
                ax=ax
            )

            chart_style(ax, "Sebaran Nilai Fitur")
            ax.set_xlabel(feat_sel)
            ax.set_ylabel("Frekuensi")

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with right:

            fig, ax = plt.subplots(figsize=(7, 4))

            sns.boxplot(
                x=df_filtered[feat_sel],
                color=SOFT_LILAC,
                ax=ax
            )

            chart_style(ax, "Rentang dan Sebaran Nilai")
            ax.set_xlabel(feat_sel)

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with tab2:

        st.subheader("Peta Hubungan Antarfitur")

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.heatmap(
            df_filtered[features].corr(),
            annot=True,
            cmap=sns.color_palette(
                ["#F8F2FA", "#D8B9E0", "#B47BC0", "#51265F"],
                as_cmap=True
            ),
            fmt=".2f",
            linewidths=0.5,
            ax=ax
        )

        ax.set_title(
            "Korelasi Pearson",
            fontweight="bold",
            color=DARK_PLUM
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown(
            _box_html(
                "Korelasi positif menunjukkan dua fitur cenderung bergerak "
                "searah. Korelasi negatif menunjukkan kecenderungan "
                "bergerak berlawanan. Nilai yang mendekati nol menunjukkan "
                "hubungan linear yang lebih lemah.",
                bg="#F8F2FA", border="#D8B9E0", accent="#71377E", fg="#51265F"
            ),
            unsafe_allow_html=True
        )

    with tab3:

        left, right = st.columns(2)

        with left:

            fig, ax = plt.subplots(figsize=(7, 4))

            sns.scatterplot(
                data=df_full,
                x="Avg_Credit_Limit",
                y=scatter_y,
                hue="Cluster",
                palette=CLUSTER_PALETTE,
                s=55,
                ax=ax
            )

            chart_style(ax, "Hubungan Limit dan Aktivitas Nasabah")
            ax.set_xlabel("Average Credit Limit")
            ax.set_ylabel(scatter_y)

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with right:

            fig, ax = plt.subplots(figsize=(7, 4))

            sns.scatterplot(
                data=df_full,
                x="PCA_1",
                y="PCA_2",
                hue="Cluster",
                palette=CLUSTER_PALETTE,
                s=55,
                ax=ax
            )

            chart_style(ax, "Peta Persebaran Klaster")
            ax.set_xlabel("Principal Component 1")
            ax.set_ylabel("Principal Component 2")

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.caption(
                f"Komponen PCA pertama menjelaskan {explained_var[0]*100:.2f}% "
                f"variansi dan komponen kedua menjelaskan "
                f"{explained_var[1]*100:.2f}%."
            )


# =====================================================
# HALAMAN 9: KESIMPULAN & SARAN
# =====================================================

elif page == "📝 Kesimpulan & Saran":

    st.title("📝 Kesimpulan & Saran")
    st.caption(
        "Ringkasan temuan utama segmentasi nasabah kartu kredit serta rekomendasi "
        "pengembangan model dan strategi tindak lanjut."
    )

    ks1, ks2, ks3, ks4 = st.columns(4)
    ks1.metric("Total Nasabah", f"{len(df_full):,}")
    ks2.metric("Jumlah Klaster (K)", k_val)
    ks3.metric("Silhouette Score", f"{sil_score:.4f}")
    ks4.metric("Inertia (WCSS)", f"{model.inertia_:,.2f}")

    st.divider()

    col_k, col_s = st.columns(2)

    with col_k:
        st.markdown("### 📌 Kesimpulan")
        st.markdown(f"""
        <div class="info-card">
            <h3>1. Pengelompokan Karakteristik Nasabah</h3>
            <p>
                Model <b>K-Means (K = {k_val})</b> berhasil mengelompokkan
                <b>{len(df_full):,}</b> nasabah berdasarkan 5 fitur utama
                (<i>Avg_Credit_Limit</i>, <i>Total_Credit_Cards</i>,
                <i>Total_visits_bank</i>, <i>Total_visits_online</i>, dan
                <i>Total_calls_made</i>) dengan nilai <b>Silhouette Score {sil_score:.4f}</b>.
            </p>
        </div>

        <div class="info-card">
            <h3>2. Peran Preprocessing & PCA</h3>
            <p>
                Penerapan <b>StandardScaler</b> menyeimbangkan skala antarfitur sebelum
                klasterisasi, sedangkan <b>PCA</b> menjelaskan
                <b>{explained_var.sum()*100:.2f}%</b> variansi total pada dua komponen
                utama (PC1: {explained_var[0]*100:.2f}%, PC2: {explained_var[1]*100:.2f}%).
            </p>
        </div>

        <div class="info-card">
            <h3>3. Distribusi Segmen</h3>
            <p>
                Kelompok terbesar adalah <b>Kelompok {int(cluster_counts.idxmax())}</b>
                ({int(cluster_counts.max()):,} nasabah) dan kelompok terkecil adalah
                <b>Kelompok {int(cluster_counts.idxmin())}</b>
                ({int(cluster_counts.min()):,} nasabah).
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_s:
        st.markdown("### 💡 Saran")
        st.markdown("""
        <div class="info-card">
            <h3>1. Evaluasi Jumlah Klaster (K)</h3>
            <p>
                Bandingkan grafik <b>Silhouette Analysis</b> dan <b>Elbow Analysis</b>
                pada menu <i>Analisis Klaster</i> serta uji beberapa nilai <i>K</i> dan
                <i>Random State</i> untuk memastikan stabilitas segmentasi.
            </p>
        </div>

        <div class="info-card">
            <h3>2. Strategi Layanan & Penawaran per Segmen</h3>
            <p>
                Sesuaikan pendekatan penawaran dan layanan berdasarkan profil tiap klaster,
                seperti promo digital untuk nasabah beraktivitas online tinggi atau
                layanan bantuan terarah untuk nasabah dengan frekuensi panggilan/kunjungan tinggi.
            </p>
        </div>

        <div class="info-card">
            <h3>3. Pengembangan Data & Simulasi</h3>
            <p>
                Gunakan fitur <b>Simulasi Nasabah</b> (satuan maupun massal CSV) untuk
                menguji profil nasabah baru, dan pertimbangkan penambahan fitur transaksi
                atau riwayat pembayaran pada pengembangan berikutnya.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### Tabel Ringkasan Profil Tiap Kelompok")
    summary_profile_df = profile.copy()
    summary_profile_df.insert(0, "Jumlah Nasabah", cluster_counts)
    summary_profile_df.insert(
        1,
        "Persentase (%)",
        (cluster_counts / len(df_full) * 100).round(2)
    )
    summary_profile_df.index = [f"Kelompok {i}" for i in summary_profile_df.index]
    st.dataframe(summary_profile_df, use_container_width=True)


# =====================================================
# 8. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <b>CREDIT CARD CUSTOMER ANALYTICS</b><br>
    UAS MACHINE LEARNING | KELOMPOK 1<br>
    Developed with Python, Streamlit, and K-Means Clustering
</div>
""", unsafe_allow_html=True) 