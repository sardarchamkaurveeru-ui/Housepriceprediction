import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ─────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HomeValuAI",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────
#  CUSTOM CSS  (dark luxury theme)
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500&display=swap');

/* ---------- root palette ---------- */
:root {
    --bg:        #0d1117;
    --surface:   #161b22;
    --surface2:  #1f2937;
    --gold:      #c9a84c;
    --gold-light:#e8cc80;
    --text:      #e6edf3;
    --muted:     #8b949e;
    --green:     #3fb950;
    --red:       #f85149;
    --blue:      #58a6ff;
    --radius:    12px;
}

/* ---------- global reset ---------- */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid #30363d;
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }
section[data-testid="stSidebar"] .stRadio label {
    font-size: 0.95rem;
    padding: 6px 0;
}

/* ---------- main area ---------- */
.main .block-container {
    padding: 2rem 2.5rem 3rem;
    max-width: 1300px;
}

/* ---------- headings ---------- */
h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: var(--gold) !important;
}
h1 { font-size: 2.4rem !important; letter-spacing: -0.5px; }
h2 { font-size: 1.6rem !important; margin-top: 1.8rem !important; }
h3 { font-size: 1.2rem !important; color: var(--gold-light) !important; }

/* ---------- hero banner ---------- */
.hero {
    background: linear-gradient(135deg, #161b22 0%, #1a2332 50%, #0d1117 100%);
    border: 1px solid #30363d;
    border-left: 4px solid var(--gold);
    border-radius: var(--radius);
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
}
.hero h1 { margin: 0 0 0.4rem; }
.hero p  { color: var(--muted); margin: 0; font-size: 1rem; }

/* ---------- metric cards ---------- */
.metric-row { display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }
.metric-card {
    background: var(--surface);
    border: 1px solid #30363d;
    border-radius: var(--radius);
    padding: 1.2rem 1.6rem;
    flex: 1; min-width: 130px;
    text-align: center;
}
.metric-card .val {
    font-family: 'Playfair Display', serif;
    font-size: 1.8rem;
    color: var(--gold);
    display: block;
}
.metric-card .lbl { font-size: 0.78rem; color: var(--muted); margin-top: 4px; }

/* ---------- info / success blocks ---------- */
.tag {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 2px;
}
.tag-green  { background: #12261e; color: var(--green); border: 1px solid #3fb95040; }
.tag-gold   { background: #201a0a; color: var(--gold);  border: 1px solid #c9a84c40; }
.tag-blue   { background: #0f1f33; color: var(--blue);  border: 1px solid #58a6ff40; }

/* ---------- result banner ---------- */
.result-box {
    background: linear-gradient(135deg, #12261e, #0d1a14);
    border: 1px solid var(--green);
    border-radius: var(--radius);
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
}
.result-box .price {
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    color: var(--green);
}
.result-box .sub { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }

/* ---------- comparison table ---------- */
.cmp-table { width: 100%; border-collapse: collapse; margin-top: 1rem; }
.cmp-table th {
    background: var(--surface2);
    color: var(--gold);
    font-family: 'Playfair Display', serif;
    font-weight: 600;
    padding: 10px 16px;
    text-align: left;
    border-bottom: 1px solid #30363d;
}
.cmp-table td {
    padding: 10px 16px;
    border-bottom: 1px solid #21262d;
    color: var(--text);
    font-size: 0.93rem;
}
.cmp-table tr:hover td { background: #1f2937; }
.best { color: var(--green); font-weight: 600; }

/* ---------- streamlit widgets ---------- */
.stSlider > div > div > div > div { background: var(--gold) !important; }
div[data-testid="stSelectbox"] > div,
div[data-testid="stNumberInput"] input {
    background: var(--surface2) !important;
    border: 1px solid #30363d !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}
.stButton > button {
    background: linear-gradient(135deg, var(--gold), #a07830) !important;
    color: #0d1117 !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.65rem 2.5rem !important;
    letter-spacing: 0.5px;
    transition: opacity 0.2s;
    width: 100%;
}
.stButton > button:hover { opacity: 0.85; }

/* ---------- dataframe ---------- */
.stDataFrame { border: 1px solid #30363d !important; border-radius: var(--radius) !important; }

/* ---------- divider ---------- */
hr { border-color: #21262d !important; }

/* ---------- caption / small ---------- */
.stCaption, small { color: var(--muted) !important; }

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] { background: var(--surface) !important; border-radius: 8px; gap: 4px; }
.stTabs [data-baseweb="tab"] { color: var(--muted) !important; }
.stTabs [aria-selected="true"] { color: var(--gold) !important; background: var(--surface2) !important; border-radius: 6px; }

/* ---------- expander ---------- */
details { background: var(--surface) !important; border: 1px solid #30363d !important; border-radius: var(--radius) !important; }
summary { color: var(--gold) !important; }

/* ---------- radio ---------- */
.stRadio > div { gap: 0.5rem; }

/* ---------- matplotlib bg ---------- */
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
#  MATPLOTLIB STYLE (dark)
# ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#161b22",
    "axes.facecolor":    "#0d1117",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#8b949e",
    "axes.titlecolor":   "#c9a84c",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "grid.color":        "#21262d",
    "grid.linestyle":    "--",
    "grid.linewidth":    0.6,
    "text.color":        "#e6edf3",
    "font.family":       "DejaVu Sans",
    "figure.dpi":        130,
})
GOLD   = "#c9a84c"
GREEN  = "#3fb950"
BLUE   = "#58a6ff"
RED    = "#f85149"
MUTED  = "#8b949e"
LOC_COLORS = {"Urban": "#58a6ff", "Suburban": "#c9a84c", "Rural": "#3fb950"}

# ─────────────────────────────────────────────────────────────────
#  DATA & MODEL (cached)
# ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("house_prices.csv")
    return df

@st.cache_resource
def build_pipeline(df):
    le = LabelEncoder()
    df = df.copy()
    df["location_enc"] = le.fit_transform(df["location"])

    FEATURES = ["area_sqft","bedrooms","bathrooms","floors","garage",
                "location_enc","age_years","distance_city_km","pool"]
    X = df[FEATURES]
    y = df["price_lakhs"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)

    param_grid = {"n_estimators":[100,200],"max_depth":[10,None],"min_samples_split":[2,5]}
    gs = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=5, scoring="r2", n_jobs=-1)
    gs.fit(X_train, y_train)
    rf = gs.best_estimator_
    rf_pred = rf.predict(X_test)

    lr_cv = cross_val_score(LinearRegression(), X_scaled, y, cv=5, scoring="r2")
    rf_cv = cross_val_score(rf, X_scaled, y, cv=5, scoring="r2")

    return {
        "lr": lr, "rf": rf, "scaler": scaler, "le": le,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "lr_pred": lr_pred, "rf_pred": rf_pred,
        "lr_cv": lr_cv, "rf_cv": rf_cv,
        "features": FEATURES, "best_params": gs.best_params_,
        "loc_classes": list(le.classes_),
        "X_scaled": X_scaled, "y": y,
    }

def eval_metrics(y_true, y_pred):
    return {
        "R² Score":  round(r2_score(y_true, y_pred), 4),
        "MAE (₹L)":  round(mean_absolute_error(y_true, y_pred), 3),
        "RMSE (₹L)": round(np.sqrt(mean_squared_error(y_true, y_pred)), 3),
    }

# ─────────────────────────────────────────────────────────────────
#  LOAD
# ─────────────────────────────────────────────────────────────────
try:
    df = load_data()
except FileNotFoundError:
    st.error("❌ `house_prices.csv` not found — place it in the same folder as `app.py`.")
    st.stop()

pipe = build_pipeline(df)

# ─────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 1.5rem;'>
        <div style='font-size:2.5rem;'>🏡</div>
        <div style='font-family:Playfair Display,serif;font-size:1.3rem;color:#c9a84c;font-weight:700;'>HomeValuAI</div>
        <div style='font-size:0.75rem;color:#8b949e;margin-top:4px;'>House Price Prediction</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠  Overview",
        "📊  Data Explorer",
        "📈  EDA & Insights",
        "🤖  Model Evaluation",
        "🔮  Predict Price",
    ])
    st.markdown("---")
    st.markdown(f"<small>Dataset · **{df.shape[0]} rows · {df.shape[1]} cols**</small>", unsafe_allow_html=True)
    st.markdown(f"<small>Best Model · **Random Forest**</small>", unsafe_allow_html=True)
    st.markdown(f"<small>RF R² · **{eval_metrics(pipe['y_test'], pipe['rf_pred'])['R² Score']}**</small>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
#  PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════
if page == "🏠  Overview":
    st.markdown("""
    <div class='hero'>
        <h1>🏡 HomeValuAI</h1>
        <p>A complete Machine Learning project — from raw data to deployment-ready house price predictions.</p>
    </div>
    """, unsafe_allow_html=True)

    # Metrics
    lr_m = eval_metrics(pipe["y_test"], pipe["lr_pred"])
    rf_m = eval_metrics(pipe["y_test"], pipe["rf_pred"])
    avg_price = df["price_lakhs"].mean()
    max_price = df["price_lakhs"].max()

    st.markdown(f"""
    <div class='metric-row'>
        <div class='metric-card'><span class='val'>{df.shape[0]}</span><div class='lbl'>Total Records</div></div>
        <div class='metric-card'><span class='val'>{df.shape[1]-1}</span><div class='lbl'>Features</div></div>
        <div class='metric-card'><span class='val'>₹{avg_price:.0f}L</span><div class='lbl'>Avg Price</div></div>
        <div class='metric-card'><span class='val'>₹{max_price:.0f}L</span><div class='lbl'>Max Price</div></div>
        <div class='metric-card'><span class='val'>{rf_m['R² Score']}</span><div class='lbl'>Best R² (RF)</div></div>
        <div class='metric-card'><span class='val'>{rf_m['MAE (₹L)']}L</span><div class='lbl'>Best MAE</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns([1.4, 1])

    with col1:
        st.subheader("📋 About This Project")
        st.markdown("""
        This end-to-end ML project predicts Indian house prices (in ₹ Lakhs) using two regression
        models trained on a curated 183-sample dataset.

        **Workflow:**
        - Data loading & inspection with **Pandas / NumPy**
        - Visual exploration with **Matplotlib & Seaborn**
        - Categorical encoding via **LabelEncoder** (location)
        - Feature scaling with **StandardScaler**
        - 80 / 20 train-test split
        - **Linear Regression** — interpretable baseline
        - **Random Forest** tuned with **GridSearchCV** (5-fold CV)
        - Evaluation via R², MAE, RMSE & **Cross-Validation**
        - Interactive prediction with a live **Streamlit** UI
        """)

    with col2:
        st.subheader("🗂 Feature Reference")
        feat_df = pd.DataFrame({
            "Feature": ["area_sqft","bedrooms","bathrooms","floors","garage",
                        "location","age_years","distance_city_km","pool","price_lakhs"],
            "Type": ["Numeric","Numeric","Numeric","Numeric","Binary",
                     "Categorical","Numeric","Numeric","Binary","🎯 Target"],
        })
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("🧠 ML Concepts Used")
    concepts = ["Pandas","NumPy","Matplotlib","Seaborn","LabelEncoder",
                "StandardScaler","train_test_split","LinearRegression",
                "RandomForestRegressor","GridSearchCV","cross_val_score",
                "R² / MAE / RMSE","Feature Importance"]
    tags = "".join([f"<span class='tag tag-gold'>{c}</span>" for c in concepts])
    st.markdown(tags, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
#  PAGE: DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════
elif page == "📊  Data Explorer":
    st.markdown("<h1>📊 Data Explorer</h1>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Sample Data", "Statistics", "Data Quality"])

    with tab1:
        n = st.slider("Rows to display", 5, 50, 10)
        st.dataframe(df.head(n), use_container_width=True)

    with tab2:
        st.subheader("Statistical Summary")
        st.dataframe(df.describe().round(3), use_container_width=True)

        st.subheader("Value Counts — Location")
        loc_vc = df["location"].value_counts().reset_index()
        loc_vc.columns = ["Location","Count"]
        loc_vc["Avg Price (₹L)"] = loc_vc["Location"].map(df.groupby("location")["price_lakhs"].mean().round(1))
        st.dataframe(loc_vc, use_container_width=True, hide_index=True)

    with tab3:
        missing = df.isnull().sum()
        if missing.sum() == 0:
            st.success("✅ Zero missing values across all columns.")
        else:
            st.dataframe(missing[missing > 0].rename("Missing Count"))

        dups = df.duplicated().sum()
        if dups == 0:
            st.success("✅ No duplicate rows.")
        else:
            st.warning(f"⚠️ {dups} duplicate rows found.")

        st.subheader("Column Data Types")
        dtype_df = pd.DataFrame(df.dtypes, columns=["dtype"]).reset_index()
        dtype_df.columns = ["Column","Type"]
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════
#  PAGE: EDA & INSIGHTS
# ═══════════════════════════════════════════════════════════════════
elif page == "📈  EDA & Insights":
    st.markdown("<h1>📈 EDA & Insights</h1>", unsafe_allow_html=True)

    # 1. Price distribution
    st.subheader("1 · Price Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#161b22")

    axes[0].hist(df["price_lakhs"], bins=28, color=GOLD, edgecolor="#0d1117", alpha=0.9)
    axes[0].set_title("Histogram", fontsize=11)
    axes[0].set_xlabel("Price (₹ Lakhs)")
    axes[0].set_ylabel("Count")
    axes[0].axvline(df["price_lakhs"].mean(), color=GREEN, lw=1.5, linestyle="--", label=f"Mean ₹{df['price_lakhs'].mean():.0f}L")
    axes[0].axvline(df["price_lakhs"].median(), color=BLUE, lw=1.5, linestyle=":", label=f"Median ₹{df['price_lakhs'].median():.0f}L")
    axes[0].legend(fontsize=8)

    bp = axes[1].boxplot(df["price_lakhs"], patch_artist=True, notch=True,
                         boxprops=dict(facecolor=GOLD+"40", color=GOLD),
                         medianprops=dict(color=GREEN, lw=2),
                         whiskerprops=dict(color=MUTED),
                         capprops=dict(color=MUTED),
                         flierprops=dict(markerfacecolor=RED, marker="o", markersize=4))
    axes[1].set_title("Boxplot", fontsize=11)
    axes[1].set_ylabel("Price (₹ Lakhs)")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 2. Price by location
    st.subheader("2 · Price by Location")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#161b22")

    locs = ["Rural","Suburban","Urban"]
    avgs = [df[df.location==l]["price_lakhs"].mean() for l in locs]
    bars = axes[0].bar(locs, avgs, color=[LOC_COLORS[l] for l in locs], width=0.5, edgecolor="#0d1117")
    for b, v in zip(bars, avgs):
        axes[0].text(b.get_x()+b.get_width()/2, v+2, f"₹{v:.0f}L", ha="center", fontsize=9, color="#e6edf3")
    axes[0].set_title("Average Price by Location")
    axes[0].set_ylabel("Avg Price (₹ Lakhs)")

    data_by_loc = [df[df.location==l]["price_lakhs"].values for l in locs]
    bp2 = axes[1].boxplot(data_by_loc, patch_artist=True, labels=locs,
                          boxprops=dict(facecolor="#1f2937"),
                          medianprops=dict(color=GOLD, lw=2),
                          whiskerprops=dict(color=MUTED),
                          capprops=dict(color=MUTED),
                          flierprops=dict(marker="o", markersize=3))
    for patch, loc in zip(bp2["boxes"], locs):
        patch.set_facecolor(LOC_COLORS[loc]+"40")
        patch.set_edgecolor(LOC_COLORS[loc])
    axes[1].set_title("Price Distribution by Location")
    axes[1].set_ylabel("Price (₹ Lakhs)")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 3. Correlation heatmap
    st.subheader("3 · Correlation Heatmap")
    num_cols = ["area_sqft","bedrooms","bathrooms","floors","garage",
                "age_years","distance_city_km","pool","price_lakhs"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#161b22")
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask, k=1)] = True
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlOrBr",
                ax=ax, linewidths=0.4, linecolor="#21262d",
                annot_kws={"size": 9}, vmin=-1, vmax=1)
    ax.set_title("Feature Correlation Matrix", fontsize=12)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 4. Area vs Price scatter
    st.subheader("4 · Area vs Price (coloured by Location)")
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("#161b22")
    for loc in locs:
        sub = df[df.location == loc]
        ax.scatter(sub["area_sqft"], sub["price_lakhs"],
                   label=loc, color=LOC_COLORS[loc], alpha=0.75, s=55, edgecolors="#0d1117", lw=0.4)
    ax.set_xlabel("Area (sqft)")
    ax.set_ylabel("Price (₹ Lakhs)")
    ax.set_title("Area vs Price")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 5. Feature vs Price grid
    st.subheader("5 · Key Features vs Price")
    feat_plot = ["bedrooms","age_years","distance_city_km","floors","garage","bathrooms"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    fig.patch.set_facecolor("#161b22")
    axes = axes.flatten()
    for ax, col in zip(axes, feat_plot):
        ax.scatter(df[col], df["price_lakhs"], color=BLUE, alpha=0.5, s=30, edgecolors="#0d1117", lw=0.3)
        m, b = np.polyfit(df[col], df["price_lakhs"], 1)
        xs = np.linspace(df[col].min(), df[col].max(), 100)
        ax.plot(xs, m*xs+b, color=GOLD, lw=1.5, linestyle="--")
        ax.set_xlabel(col, fontsize=9)
        ax.set_ylabel("Price (₹L)", fontsize=9)
        ax.set_title(f"{col} vs Price", fontsize=10)
        ax.grid(True)
    plt.tight_layout()
    st.pyplot(fig); plt.close()


# ═══════════════════════════════════════════════════════════════════
#  PAGE: MODEL EVALUATION
# ═══════════════════════════════════════════════════════════════════
elif page == "🤖  Model Evaluation":
    st.markdown("<h1>🤖 Model Evaluation</h1>", unsafe_allow_html=True)

    lr_m = eval_metrics(pipe["y_test"], pipe["lr_pred"])
    rf_m = eval_metrics(pipe["y_test"], pipe["rf_pred"])

    # Model comparison table
    st.subheader("Performance Comparison")
    table_html = f"""
    <table class='cmp-table'>
        <tr>
            <th>Metric</th>
            <th>📐 Linear Regression</th>
            <th>🌲 Random Forest</th>
            <th>Winner</th>
        </tr>
        <tr>
            <td>R² Score</td>
            <td>{lr_m['R² Score']}</td>
            <td class='best'>{rf_m['R² Score']}</td>
            <td><span class='tag tag-green'>Random Forest</span></td>
        </tr>
        <tr>
            <td>MAE (₹ Lakhs)</td>
            <td>{lr_m['MAE (₹L)']}</td>
            <td class='best'>{rf_m['MAE (₹L)']}</td>
            <td><span class='tag tag-green'>Random Forest</span></td>
        </tr>
        <tr>
            <td>RMSE (₹ Lakhs)</td>
            <td>{lr_m['RMSE (₹L)']}</td>
            <td class='best'>{rf_m['RMSE (₹L)']}</td>
            <td><span class='tag tag-green'>Random Forest</span></td>
        </tr>
        <tr>
            <td>CV R² Mean</td>
            <td>{pipe['lr_cv'].mean():.4f} ± {pipe['lr_cv'].std():.4f}</td>
            <td class='best'>{pipe['rf_cv'].mean():.4f} ± {pipe['rf_cv'].std():.4f}</td>
            <td><span class='tag tag-green'>Random Forest</span></td>
        </tr>
        <tr>
            <td>Best Params</td>
            <td>—</td>
            <td>{str(pipe['best_params'])}</td>
            <td>—</td>
        </tr>
    </table>
    """
    st.markdown(table_html, unsafe_allow_html=True)

    st.markdown("---")

    # 1. Actual vs Predicted
    st.subheader("1 · Actual vs Predicted")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#161b22")
    for ax, name, pred, color in zip(
        axes,
        ["Linear Regression", "Random Forest"],
        [pipe["lr_pred"], pipe["rf_pred"]],
        [BLUE, GREEN]
    ):
        ax.scatter(pipe["y_test"], pred, color=color, alpha=0.7, s=50, edgecolors="#0d1117", lw=0.4)
        mn = min(pipe["y_test"].min(), pred.min()) - 5
        mx = max(pipe["y_test"].max(), pred.max()) + 5
        ax.plot([mn,mx],[mn,mx], color=GOLD, lw=1.5, linestyle="--", label="Perfect fit")
        ax.set_xlabel("Actual Price (₹L)")
        ax.set_ylabel("Predicted Price (₹L)")
        ax.set_title(name)
        ax.legend(fontsize=8)
        ax.grid(True)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 2. Residuals
    st.subheader("2 · Residual Plots")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.patch.set_facecolor("#161b22")
    for ax, name, pred, color in zip(
        axes,
        ["Linear Regression", "Random Forest"],
        [pipe["lr_pred"], pipe["rf_pred"]],
        [BLUE, GREEN]
    ):
        res = pipe["y_test"].values - pred
        ax.scatter(pred, res, color=color, alpha=0.6, s=40, edgecolors="#0d1117", lw=0.3)
        ax.axhline(0, color=GOLD, lw=1.5, linestyle="--")
        ax.set_xlabel("Predicted Price (₹L)")
        ax.set_ylabel("Residual")
        ax.set_title(f"{name} — Residuals")
        ax.grid(True)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 3. Feature Importance
    st.subheader("3 · Feature Importance (Random Forest)")
    importances = pipe["rf"].feature_importances_
    feat_names = [f.replace("_enc","").replace("_"," ").title() for f in pipe["features"]]
    idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#161b22")
    colors = [GOLD if importances[i] == importances.max() else BLUE+"99" for i in idx]
    bars = ax.barh([feat_names[i] for i in idx], importances[idx], color=colors, edgecolor="#0d1117")
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importances")
    ax.grid(True, axis="x")
    for bar, val in zip(bars, importances[idx]):
        ax.text(val + 0.001, bar.get_y()+bar.get_height()/2, f"{val:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 4. Cross Validation
    st.subheader("4 · 5-Fold Cross Validation R²")
    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor("#161b22")
    folds = [f"Fold {i+1}" for i in range(5)]
    x = np.arange(5)
    w = 0.35
    ax.bar(x - w/2, pipe["lr_cv"], w, label="Linear Regression", color=BLUE+"cc", edgecolor="#0d1117")
    ax.bar(x + w/2, pipe["rf_cv"], w, label="Random Forest", color=GREEN+"cc", edgecolor="#0d1117")
    ax.set_xticks(x); ax.set_xticklabels(folds)
    ax.set_ylabel("R² Score")
    ax.set_title("5-Fold Cross Validation R² per Fold")
    ax.axhline(pipe["lr_cv"].mean(), color=BLUE, lw=1, linestyle=":", alpha=0.7)
    ax.axhline(pipe["rf_cv"].mean(), color=GREEN, lw=1, linestyle=":", alpha=0.7)
    ax.set_ylim(0.97, 1.01)
    ax.legend()
    ax.grid(True, axis="y")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 5. R² bar
    st.subheader("5 · R² Score Summary")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fig.patch.set_facecolor("#161b22")
    models = ["Linear\nRegression", "Random\nForest"]
    r2s = [lr_m["R² Score"], rf_m["R² Score"]]
    bars = ax.bar(models, r2s, color=[BLUE, GREEN], width=0.45, edgecolor="#0d1117")
    for bar, val in zip(bars, r2s):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.0003, f"{val}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0.99, 1.002)
    ax.set_ylabel("R² Score")
    ax.set_title("R² Score Comparison")
    ax.grid(True, axis="y")
    plt.tight_layout()
    st.pyplot(fig); plt.close()


# ═══════════════════════════════════════════════════════════════════
#  PAGE: PREDICT
# ═══════════════════════════════════════════════════════════════════
elif page == "🔮  Predict Price":
    st.markdown("<h1>🔮 Predict House Price</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;'>Fill in the property details below to get an instant price estimate.</p>", unsafe_allow_html=True)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🏗 Property Details**")
        area      = st.number_input("Area (sqft)", min_value=500, max_value=6000, value=1800, step=50)
        bedrooms  = st.selectbox("Bedrooms", [1,2,3,4,5], index=2)
        bathrooms = st.selectbox("Bathrooms", [1,2,3,4,5], index=1)
        floors    = st.selectbox("Floors", [1,2,3,4], index=1)

    with col2:
        st.markdown("**📍 Location & Extras**")
        location  = st.selectbox("Location", pipe["loc_classes"])
        garage    = st.selectbox("Garage Spaces", [0,1,2])
        pool      = st.selectbox("Swimming Pool", ["No","Yes"])
        age       = st.number_input("House Age (years)", min_value=0, max_value=50, value=5, step=1)

    with col3:
        st.markdown("**📏 Proximity**")
        dist_city = st.number_input("Distance from City (km)", min_value=0, max_value=60, value=8, step=1)
        st.markdown("<br>", unsafe_allow_html=True)
        model_choice = st.radio("Model", ["🌲 Random Forest", "📐 Linear Regression"])
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🔮 Predict Price")

    if predict_btn:
        loc_enc  = pipe["le"].transform([location])[0]
        pool_val = 1 if pool == "Yes" else 0
        inp      = np.array([[area, bedrooms, bathrooms, floors,
                              garage, loc_enc, age, dist_city, pool_val]])
        inp_sc   = pipe["scaler"].transform(inp)

        model    = pipe["rf"] if "Random" in model_choice else pipe["lr"]
        pred     = model.predict(inp_sc)[0]
        model_name = "Random Forest" if "Random" in model_choice else "Linear Regression"

        # Result
        st.markdown(f"""
        <div class='result-box'>
            <div style='color:#8b949e;font-size:0.9rem;margin-bottom:0.5rem;'>Estimated Price</div>
            <div class='price'>₹ {pred:.2f} Lakhs</div>
            <div class='sub'>Model: {model_name} &nbsp;|&nbsp; Location: {location} &nbsp;|&nbsp; Area: {area} sqft</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # Input summary + gauge figure side-by-side
        c1, c2 = st.columns([1, 1.2])

        with c1:
            st.subheader("📋 Input Summary")
            summary = {
                "Area (sqft)": area, "Bedrooms": bedrooms, "Bathrooms": bathrooms,
                "Floors": floors, "Garage": garage, "Location": location,
                "Age (yrs)": age, "Dist. City (km)": dist_city,
                "Pool": pool, "Model": model_name,
            }
            sum_df = pd.DataFrame(summary.items(), columns=["Feature","Value"])
            st.dataframe(sum_df, use_container_width=True, hide_index=True)

        with c2:
            st.subheader("📊 Price vs Dataset Range")
            fig, ax = plt.subplots(figsize=(7, 4))
            fig.patch.set_facecolor("#161b22")
            ax.hist(df["price_lakhs"], bins=28, color=BLUE+"55", edgecolor="#0d1117")
            ax.axvline(pred, color=GREEN, lw=2.5, linestyle="-", label=f"Your house: ₹{pred:.1f}L")
            ax.axvline(df["price_lakhs"].mean(), color=GOLD, lw=1.5, linestyle="--", label=f"Dataset mean: ₹{df['price_lakhs'].mean():.0f}L")
            ax.set_xlabel("Price (₹ Lakhs)")
            ax.set_ylabel("Count")
            ax.set_title("Where does your house sit?")
            ax.legend(fontsize=8)
            ax.grid(True)
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        # Percentile note
        pct = (df["price_lakhs"] < pred).mean() * 100
        if pct > 75:
            tag_cls, note = "tag-gold", f"Top {100-pct:.0f}% most expensive in the dataset"
        elif pct < 25:
            tag_cls, note = "tag-blue", f"Bottom {pct:.0f}% — more affordable than most"
        else:
            tag_cls, note = "tag-green", f"Mid-range — more expensive than {pct:.0f}% of properties"
        st.markdown(f"<span class='tag {tag_cls}'>{note}</span>", unsafe_allow_html=True)
