# 🏡 HomeValuAI — House Price Prediction

A complete end-to-end Machine Learning project built with Python & Streamlit.

---

## 📁 Project Structure

```
house_price_project/
├── app.py               ← Main Streamlit application
├── house_prices.csv     ← Dataset (183 rows × 10 columns)
├── requirements.txt     ← Python dependencies
└── README.md            ← This file
```

---

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Launch the app
```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**

---

## 🧠 ML Concepts Covered

| Concept | Usage |
|---|---|
| `pandas` / `numpy` | Data loading & manipulation |
| `matplotlib` / `seaborn` | EDA visualisations |
| `LabelEncoder` | Encoding `location` column |
| `StandardScaler` | Feature normalisation |
| `train_test_split` | 80 / 20 split |
| `LinearRegression` | Baseline regression model |
| `RandomForestRegressor` | Advanced ensemble model |
| `GridSearchCV` | Hyperparameter tuning (5-fold) |
| `cross_val_score` | 5-fold CV evaluation |
| `R²`, `MAE`, `RMSE` | Model evaluation metrics |
| Feature Importance | Random Forest built-in |

---

## 📊 Dataset Features

| Column | Type | Description |
|---|---|---|
| area_sqft | Numeric | House area in square feet |
| bedrooms | Numeric | Number of bedrooms |
| bathrooms | Numeric | Number of bathrooms |
| floors | Numeric | Number of floors |
| garage | Binary | Garage spaces (0–2) |
| location | Categorical | Urban / Suburban / Rural |
| age_years | Numeric | Age of the house in years |
| distance_city_km | Numeric | Distance from city centre (km) |
| pool | Binary | Swimming pool (1=Yes, 0=No) |
| price_lakhs | **Target** | Price in ₹ Lakhs |

---

## 📑 App Pages

| Page | What You'll See |
|---|---|
| 🏠 Overview | Project summary, feature reference, tags |
| 📊 Data Explorer | Raw data, statistics, data quality checks |
| 📈 EDA & Insights | 5 chart sections: distributions, correlations, scatter plots |
| 🤖 Model Evaluation | Metrics table, Actual vs Predicted, Residuals, Feature Importance, CV |
| 🔮 Predict Price | Interactive form → real-time price prediction with context gauge |

---

## 📈 Model Results

| Model | R² Score | MAE | RMSE |
|---|---|---|---|
| Linear Regression | ~0.9960 | ~1.6 | ~2.3 |
| **Random Forest** | **~0.9987** | **~0.9** | **~1.4** |

---

*Built with ❤️ using Python, Scikit-learn & Streamlit*
