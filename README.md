# konut-fiyati-tahmini-svr
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ==========================================
# 1. KONUT VERİ SETİ YÜKLEME
# ==========================================
CSV_PATH = "konut_verisi.csv"   # Kendi konut CSV dosyan varsa adını buraya yaz
TARGET_COL = "konut_fiyati"     # Kendi CSV dosyandaki hedef (fiyat/değer) sütun adı

if os.path.exists(CSV_PATH):
    df = pd.read_csv(CSV_PATH)
    print(f"Yerel konut veri seti yüklendi: {CSV_PATH}")
else:
    # Yerel CSV yoksa yerleşik konut veri seti + kategorik bölge sınıfı ile çalışır
    raw = fetch_california_housing(as_frame=True)
    df = raw.frame.copy()
    df["Bolge_Segmenti"] = pd.qcut(
        df["MedInc"],
        q=4,
        labels=["Bolge_A", "Bolge_B", "Bolge_C", "Bolge_D"]
    ).astype(str)

    # Ön işleme testini göstermek için birkaç örnek eksik (NaN) değer ekleyelim
    rng = np.random.default_rng(42)
    nan_idx = rng.choice(df.index, size=16, replace=False)
    df.loc[nan_idx[:8], "AveRooms"] = np.nan
    df.loc[nan_idx[8:], "Bolge_Segmenti"] = np.nan

    TARGET_COL = "MedHouseVal"
    print("Yerel CSV bulunamadı; yerleşik konut veri seti (MedHouseVal) kullanılıyor.")

print("\n=== 1. KONUT VERİ SETİ ÖZETİ ===")
print(f"Boyut (Satır, Sütun): {df.shape}")
print("\nVeri Tipleri:\n", df.dtypes)
print("\nEksik Değer Sayıları:\n", df.isnull().sum())
print("\nSayısal İstatistiksel Özet:\n", df.describe().T[["count", "mean", "std", "min", "50%", "max"]])

# Hedef sütunda eksik satır varsa temizle
df = df.dropna(subset=[TARGET_COL]).copy()

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if TARGET_COL in numeric_cols:
    numeric_cols.remove(TARGET_COL)
categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

# ==========================================
# 2. KEŞİFÇİ VERİ ANALİZİ (EDA) - GRAFİKLER
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Grafik 1: Konut Fiyatı / Hedef Değişken Dağılımı
sns.histplot(df[TARGET_COL], bins=30, kde=True, ax=axes[0], color="#1e4e79")
axes[0].set_title(f"Konut Hedef Değişkeni Dağılımı ({TARGET_COL})")
axes[0].set_xlabel(TARGET_COL)
axes[0].set_ylabel("Konut Adedi")

# Grafik 2: Korelasyon Isı Haritası
corr_cols = numeric_cols + [TARGET_COL]
corr_matrix = df[corr_cols].corr()
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    square=True,
    ax=axes[1],
    cbar_kws={"shrink": 0.8}
)
axes[1].set_title("Konut Değişkenleri Korelasyon Isı Haritası")

plt.tight_layout()
plt.savefig("konut_eda_analizi.png", dpi=300)
plt.close()

# ==========================================
# 3. TRAIN-TEST SPLIT & DATA LEAKAGE ÖNLEME
# ==========================================
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

# Test seti eğitimden tamamen ayrı tutulur (Data Leakage önleme)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ],
    remainder="drop"
)

svr_estimator = SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale")

model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", TransformedTargetRegressor(
        regressor=svr_estimator,
        transformer=StandardScaler()
    ))
])

# Yalnızca eğitim setiyle fit edilir
model_pipeline.fit(X_train, y_train)

# ==========================================
# 4. MODEL DEĞERLENDİRME VE METRİK YORUMLAMA
# ==========================================
y_pred = model_pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n=== 2. SVR MODEL DEĞERLENDİRME METRİKLERİ ===")
print(f"R² Skoru : {r2:.4f}")
print(f"MAE      : {mae:.4f}")
print(f"RMSE     : {rmse:.4f}")

print("\n=== 3. SONUÇ YORUMU ===")
print(f"- R² ({r2:.4f}): Model, test setindeki konut fiyatı varyansının %{r2 * 100:.1f}'ini açıklamaktadır.")
print(f"- MAE ({mae:.4f}): Konut fiyatı tahminlerinde ortalama mutlak hata {mae:.4f} birimdir.")
print(f"- RMSE ({rmse:.4f}): Kök ortalama kare hata {rmse:.4f} birim olarak hesaplanmıştır.")
if rmse > mae * 1.25:
    print("- Not: RMSE'nin MAE'den yüksek olması, çok yüksek/uç fiyatlı konutlarda hatanın büyüdüğünü gösterir.")

# Grafik 3: Gerçek vs. Tahmin Edilen Konut Değerleri
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color="#1e4e79", edgecolors="none", label="Test Konut Tahminleri")
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="İdeal Tahmin Doğrusu (y = ŷ)")
plt.xlabel(f"Gerçek Konut Değeri ({TARGET_COL})")
plt.ylabel(f"SVR Tahmini ({TARGET_COL})")
plt.title("Destek Vektör Regresyonu: Gerçek vs. Tahmin Konut Fiyatları")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("konut_svr_tahmin_grafigi.png", dpi=300)
plt.close()

print("\nGrafikler oluşturuldu: 'konut_eda_analizi.png' ve 'konut_svr_tahmin_grafigi.png'")
# Destek Vektör Regresyonu (SVR) ile Konut Fiyatı Tahmini

Bu depo, Makine Öğrenmesi dersi kapsamında *Tahmin / Regresyon* problemi olarak *Destek Vektör Regresyonu (Support Vector Regression - SVR)* algoritması ile konut fiyatı tahmini gerçekleştirmek amacıyla hazırlanmıştır.

## 1. Proje Amacı ve Veri Kaynağı
* *Amaç:* Konut özelliklerine dayanarak konut fiyatını/değerini tahmin eden bir SVR modeli kurmak, veri ön işleme ve keşifçi veri analizi adımlarını uygulamak ve model performansını değerlendirmek.
* *Veri Kaynağı:* Konut veri seti (konut_verisi.csv veya yerleşik konut veri seti). Kaggle/UCI üzerinden seçtiğiniz konut veri setinin adı ve bağlantısı buraya eklenmelidir.

## 2. Ön İşleme ve Veri Sızıntısının Önlenmesi
* *Eksik Veri (NaN):* Sayısal konut özelliklerinde median, kategorik özelliklerde most_frequent stratejisi uygulanmıştır.
* *Kodlama ve Ölçeklendirme:* Kategorik sütunlar OneHotEncoder ile kodlanmış; SVR'nin mesafe ve çekirdek tabanlı yapısı nedeniyle özellikler ve hedef değişken StandardScaler ile ölçeklendirilmiştir.
* *Data Leakage Önleme:* train_test_split (%80 eğitim / %20 test) sonrasında tüm dönüşüm ve ölçeklendirme adımları Pipeline ve TransformedTargetRegressor içinde yalnızca eğitim setine (fit) uygulanmıştır.

## 3. Keşifçi Veri Analizi (EDA) ve Görseller
Veri setinin boyutu, veri tipleri ve istatistiksel özetleri kod çalıştırıldığında üretilir.
* *Hedef Dağılımı ve Korelasyon Isı Haritası:* konut_eda_analizi.png
* *Gerçek vs. Tahmin Grafiği:* konut_svr_tahmin_grafigi.png

## 4. Model Değerlendirme ve Metrik Yorumu
Test seti üzerinde hesaplanan metrikler:
* *R²:* (Çıktıdaki değeri yaz)
* *MAE:* (Çıktıdaki değeri yaz)
* *RMSE:* (Çıktıdaki değeri yaz)

## 5. Çalıştırma
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
python konut_svr_tahmin.py
git init
git add .
git commit -m "Destek Vektor Regresyonu ile Konut Fiyatı Tahmini ödevi eklendi"
git branch -M main
git remote add origin https://github.com/KULLANICI_ADIN/konut-fiyati-tahmini-svr.git
git push -u origin main
