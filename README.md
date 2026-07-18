# Week 3 Internship Task — Dimensionality Reduction & FastAPI Dashboard

**PCA-Based Dimensionality Reduction and Model Deployment via FastAPI**

Internship: ITSimplera AI/ML Track — Week 3
Submission Deadline: Friday, 18 July 2026

---

## 📌 Project Overview

This project builds on Week 2's steel plant energy consumption model in two parts:

1. **`notebooks/week3_pca.ipynb`** — Applies PCA (Principal Component Analysis) to
   reduce the 18 engineered features from Week 2 while preserving as much predictive
   accuracy as possible, and compares 3-component vs. 95%-variance vs. original
   full-feature models.
2. **FastAPI Dashboard (`main.py` + `templates/` + `static/`)** — Deploys the trained
   pipeline as a live web application with a home page, an EDA/PCA insights dashboard,
   and a real-time prediction form.

Together, these represent the full "before and after" of building a production ML
model: compressing the input space, then serving the trained model to real users.

---

## 📊 Dataset & Model Source

- **Source data:** the Week 2 engineered dataset (`steel_data_engineered.csv`),
  35,040 rows, same feature engineering (datetime extraction, `Power_Factor_Ratio`,
  one-hot encoded categoricals).
- **Base model:** Random Forest Regressor — the best performer from Week 2's
  cross-validation comparison (RMSE 1.116, R² 0.9989 on 18 features).
- **Saved pipeline:** `model_pipeline.joblib` bundles the fitted `StandardScaler`,
  the fitted `PCA` transformer, the number of components needed for 95% variance,
  the trained Random Forest model, and the exact feature name order — so
  preprocessing is never lost when the model is loaded elsewhere.

---

## ⚙️ Environment Setup

### Notebook (Part 1)
Open `notebooks/week3_pca.ipynb` in Jupyter or Google Colab and run all cells top
to bottom. Requires the same libraries as Week 2, plus nothing extra (PCA/StandardScaler
come from scikit-learn, already required).

### FastAPI App (Part 2)
```bash
git clone https://github.com/tousifkhan4890/steel-energy-fastapi-dashboard.git
cd steel-energy-fastapi-dashboard

python -m venv myenv
.\myenv\Scripts\Activate.ps1      # Windows PowerShell
# source myenv/bin/activate       # macOS/Linux

pip install -r requirements.txt

uvicorn main:app --reload
```

Then open your browser to **http://127.0.0.1:8000**

> **Note:** `model_pipeline.joblib` is tracked with **Git LFS** (it's ~230 MB, over
> GitHub's normal file size limit). Make sure Git LFS is installed
> (`git lfs install`) before cloning, or the file will download as a small pointer
> file instead of the real model.

---

## 🛠️ Part 1: Dimensionality Reduction with PCA

1. Reloaded Week 2's engineered dataset and recreated the exact same preprocessing
   (drop leakage columns → one-hot encode → 80/20 split, `random_state=42`).
2. Fit `StandardScaler` and `PCA` on the **training set only**, then transformed
   both train and test sets — avoiding data leakage from the test set into the
   fitted transformers.
3. Applied PCA with `n_components=18` (full feature count) to see all variance
   explained before choosing a cutoff.
4. Plotted a scree plot and a cumulative explained variance curve with a 95%
   threshold line — **11 of 18 components** were needed to reach ~97% of the
   original variance.
5. Retrained Random Forest three ways: original 18 features, 3 PCA components,
   and 11 PCA components (95% variance).
6. Built a PCA loading heatmap to interpret which original features drive the
   first 3 components.

### Results

| Model Version | Test RMSE | Test R² |
|---|---|---|
| Original (18 features) | 1.116 | 0.9989 |
| PCA — 3 Components | 5.268 | 0.9756 |
| PCA — 11 Components (95% variance) | 3.012 | 0.9920 |

**Key findings:**
- PC1 reflects power-factor/electrical behavior and time-of-day effects.
- PC2 reflects overall energy intensity (tied closely to CO2 emissions and load).
- PC3 reflects weekend/operational schedule effects.
- Accuracy drops meaningfully at 3 components but is largely recovered at 11
  components, while still cutting dimensionality by ~39%.
- **Recommendation:** for a memory-constrained device, the 3-component model is
  a reasonable tradeoff (still R² 0.9756 with minimal footprint); for balanced
  accuracy and compression, the 11-component (95% variance) model is preferred;
  for accuracy-critical, non-constrained deployments, the original 18-feature
  model remains best.

*(Full analysis, charts, and the written Dimensionality Reduction Report are in
`notebooks/week3_pca.ipynb`.)*

---

## 🚀 Part 2: FastAPI Dashboard

### Routes

| Route | Method | Description |
|---|---|---|
| `/` | GET | Welcome/home page with navigation bar |
| `/dashboard` | GET | Displays 4 key charts: scree plot, cumulative variance, RMSE comparison, PCA loading heatmap |
| `/predict` | GET | Displays the prediction form |
| `/predict` | POST | Accepts form input, rebuilds the exact training-time feature vector (including one-hot encoding and the engineered `Power_Factor_Ratio`), applies the saved scaler + PCA transform, and returns a live prediction |

### Project structure

```
.
├── main.py                      # FastAPI application
├── templates/
│   ├── home.html
│   ├── dashboard.html
│   └── predict.html
├── static/
│   ├── scree_plot.png
│   ├── cumulative_variance.png
│   ├── pca_rmse_comparison.png
│   └── pca_loading_heatmap.png
├── notebooks/
│   └── week3_pca.ipynb
├── model_pipeline.joblib        # tracked via Git LFS
├── steel_data_engineered.csv
├── requirements.txt
├── .gitattributes                # Git LFS tracking rule for *.joblib
├── .gitignore
└── README.md
```

### How prediction works

The form asks the user for the original, human-readable inputs (electrical
readings, hour, month, Load Type, Week Status, Day of Week) rather than the raw
one-hot encoded columns the model was trained on. The `/predict` route in
`main.py`:
1. Computes `Power_Factor_Ratio` from the two power factor inputs (matching the
   Week 2 feature engineering, including the divide-by-zero safeguard).
2. Reconstructs the one-hot encoded columns to match training exactly (`drop_first=True`
   was used, so `Light_Load`, `Weekday`, and `Friday` are the implicit baseline
   categories).
3. Applies the saved `StandardScaler`, then the saved `PCA` transform, then slices
   to the 11 components used by the deployed model.
4. Returns the prediction on the same page.

---

## 📈 Model Deployed

The **95%-variance PCA model (11 components) + Random Forest** is used in the
live app — chosen as the practical balance between dimensionality reduction and
retained accuracy (R² 0.9920, RMSE 3.012).

---

## 🖼️ Screenshots

### PCA Analysis Charts (from `static/`)

**Scree Plot — Explained Variance per Component**
![Scree Plot](static/scree_plot.png)

**Cumulative Explained Variance (95% Threshold)**
![Cumulative Variance](static/cumulative_variance.png)

**RMSE Comparison: Original vs PCA-Reduced Models**
![RMSE Comparison](static/pca_rmse_comparison.png)

**PCA Loading Heatmap**
![PCA Loading Heatmap](static/pca_loading_heatmap.png)

### Live App Screenshots

**Home Page**
![Home Page](screenshots/home_page.png)

**Dashboard Page**
![Dashboard Page](screenshots/dashboard_page.png)

**Prediction Result**
![Prediction Result](screenshots/predict_result.png)

---

## ✅ Conclusion

This project demonstrates the full lifecycle of taking a trained model from
notebook experimentation to a servable web application: reducing input
dimensionality with PCA while quantifying the accuracy tradeoff, persisting the
entire preprocessing + model pipeline with `joblib`, and exposing it through a
FastAPI backend with a simple, functional dashboard and prediction interface.
