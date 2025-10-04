"""
MODEL ESTIMASI HARGA RUMAH
Implementasi Regresi Linear Berganda dengan Python
Tanpa Input CSV - Data di-generate otomatis
"""

# ============================================
# 1. IMPORT LIBRARIES
# ============================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Mode non-interactive, tidak tampilkan window
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("MODEL ESTIMASI HARGA RUMAH - REGRESI LINEAR BERGANDA")
print("="*70)
print("\n[INFO] Semua libraries berhasil di-import!")
print("[INFO] Mode: Non-interactive (plot disimpan ke file)")

# Set style untuk visualisasi
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================
# 2. GENERATE DATA
# ============================================

def generate_housing_data(n_samples=50):
    """
    Generate data harga rumah sintetis yang realistis
    PENTING: Menggunakan seed yang sama dengan template Excel
    """
    np.random.seed(42)  # Seed yang sama untuk konsistensi
    
    print(f"\n[PROSES] Generating {n_samples} data rumah...")
    
    data = []
    for i in range(n_samples):
        luas_tanah = np.random.randint(100, 500)
        luas_bangunan = int(luas_tanah * (0.4 + np.random.random() * 0.4))
        kamar_tidur = np.random.randint(2, 6)
        kamar_mandi = np.random.randint(1, 4)
        jarak = round(np.random.uniform(2, 22), 1)
        umur = np.random.randint(0, 25)
        
        # Formula harga dengan noise
        harga = (150 + 
                luas_tanah * 0.8 + 
                luas_bangunan * 1.5 + 
                kamar_tidur * 80 + 
                kamar_mandi * 50 - 
                jarak * 25 - 
                umur * 15)
        
        # Tambah variasi random
        harga = harga * (0.85 + np.random.random() * 0.3)
        harga = round(harga)
        
        data.append({
            'Luas_Tanah': luas_tanah,
            'Luas_Bangunan': luas_bangunan,
            'Kamar_Tidur': kamar_tidur,
            'Kamar_Mandi': kamar_mandi,
            'Jarak_ke_Kota': jarak,
            'Umur_Bangunan': umur,
            'Harga': harga
        })
    
    return pd.DataFrame(data)

print("\n" + "="*70)
print("TAHAP 1: LOADING & PERSIAPAN DATA")
print("="*70)

# Coba load dari CSV terlebih dahulu
csv_file = 'data_harga_rumah.csv'
try:
    print(f"\n[INFO] Mencoba membaca file: {csv_file}")
    df = pd.read_csv(csv_file)
    print(f"[SUKSES] Data berhasil dimuat dari CSV: {len(df)} sampel")
    print("[INFO] Menggunakan data yang sudah ada")
except FileNotFoundError:
    print(f"[INFO] File {csv_file} tidak ditemukan")
    print("[INFO] Generating data baru...")
    df = generate_housing_data(50)
    df.to_csv(csv_file, index=False)
    print(f"[SUKSES] Data berhasil di-generate: {len(df)} sampel")
    print(f"[SUKSES] Data disimpan ke: {csv_file}")
except Exception as e:
    print(f"[WARNING] Error membaca CSV: {e}")
    print("[INFO] Generating data baru...")
    df = generate_housing_data(50)
    df.to_csv(csv_file, index=False)
    print(f"[SUKSES] Data berhasil di-generate: {len(df)} sampel")
    print(f"[SUKSES] Data disimpan ke: {csv_file}")

print("\n" + "-"*70)
print("PREVIEW DATA (5 baris pertama):")
print("-"*70)
print(df.head().to_string())

# ============================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================

print("\n" + "="*70)
print("TAHAP 2: EXPLORATORY DATA ANALYSIS (EDA)")
print("="*70)

# Statistik Deskriptif
print("\n📊 STATISTIK DESKRIPTIF:")
print("-"*70)
print(df.describe().round(2).to_string())

# Informasi Missing Values
print("\n🔍 MISSING VALUES:")
print("-"*70)
missing_values = df.isnull().sum()
print(missing_values.to_string())
if missing_values.sum() == 0:
    print("✓ Tidak ada missing values!")

# ============================================
# 4. VISUALISASI DATA
# ============================================

print("\n" + "="*70)
print("TAHAP 3: MEMBUAT VISUALISASI")
print("="*70)

print("\n[PROSES] Membuat visualisasi...")

# Figure 1: Distribusi Variabel
print("[1/5] Membuat grafik distribusi variabel...")
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Distribusi Variabel', fontsize=16, fontweight='bold')

columns = df.columns
for idx, col in enumerate(columns):
    row = idx // 4
    col_idx = idx % 4
    axes[row, col_idx].hist(df[col], bins=15, edgecolor='black', alpha=0.7, color='steelblue')
    axes[row, col_idx].set_title(col, fontweight='bold')
    axes[row, col_idx].set_xlabel('Nilai')
    axes[row, col_idx].set_ylabel('Frekuensi')
    axes[row, col_idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('01_distribusi_variabel.png', dpi=300, bbox_inches='tight')
plt.close()
print("    ✓ Disimpan: 01_distribusi_variabel.png")

# Figure 2: Correlation Matrix
print("[2/5] Membuat matriks korelasi...")
plt.figure(figsize=(10, 8))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', 
            center=0, square=True, linewidths=1, 
            cbar_kws={"shrink": 0.8}, fmt='.3f')
plt.title('Matriks Korelasi Antar Variabel', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('02_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("    ✓ Disimpan: 02_correlation_matrix.png")

# Figure 3: Scatter Plots
print("[3/5] Membuat scatter plots...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Hubungan Variabel dengan Harga', fontsize=16, fontweight='bold')

independent_vars = ['Luas_Tanah', 'Luas_Bangunan', 'Kamar_Tidur', 
                   'Kamar_Mandi', 'Jarak_ke_Kota', 'Umur_Bangunan']

for idx, var in enumerate(independent_vars):
    row = idx // 3
    col = idx % 3
    axes[row, col].scatter(df[var], df['Harga'], alpha=0.6, color='steelblue')
    axes[row, col].set_xlabel(var, fontweight='bold')
    axes[row, col].set_ylabel('Harga (juta Rp)', fontweight='bold')
    axes[row, col].set_title(f'{var} vs Harga')
    axes[row, col].grid(True, alpha=0.3)
    
    # Trendline
    z = np.polyfit(df[var], df['Harga'], 1)
    p = np.poly1d(z)
    axes[row, col].plot(df[var], p(df[var]), "r--", alpha=0.8, linewidth=2)

plt.tight_layout()
plt.savefig('03_scatter_plots.png', dpi=300, bbox_inches='tight')
plt.close()
print("    ✓ Disimpan: 03_scatter_plots.png")

# ============================================
# 5. PERSIAPAN DATA
# ============================================

print("\n" + "="*70)
print("TAHAP 4: PERSIAPAN DATA UNTUK MODELING")
print("="*70)

# Pisahkan fitur (X) dan target (y)
X = df[independent_vars]
y = df['Harga']

print(f"\n[INFO] Dimensi fitur (X): {X.shape}")
print(f"[INFO] Dimensi target (y): {y.shape}")

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n[INFO] Data Training: {len(X_train)} sampel ({len(X_train)/len(df)*100:.1f}%)")
print(f"[INFO] Data Testing:  {len(X_test)} sampel ({len(X_test)/len(df)*100:.1f}%)")

# ============================================
# 6. MEMBUAT & TRAINING MODEL
# ============================================

print("\n" + "="*70)
print("TAHAP 5: TRAINING MODEL REGRESI LINEAR")
print("="*70)

print("\n[PROSES] Inisialisasi model...")
model = LinearRegression()

print("[PROSES] Training model...")
model.fit(X_train, y_train)

print("\n✓✓✓ MODEL BERHASIL DITRAINING! ✓✓✓")

# ============================================
# 7. KOEFISIEN MODEL
# ============================================

print("\n" + "="*70)
print("📐 PERSAMAAN REGRESI")
print("="*70)

# Intercept
print(f"\nIntercept (β₀): {model.intercept_:.2f}")

# Koefisien
print("\n" + "-"*70)
print("KOEFISIEN REGRESI:")
print("-"*70)
coef_df = pd.DataFrame({
    'Variabel': independent_vars,
    'Koefisien': model.coef_
})
coef_df['Abs_Koefisien'] = coef_df['Koefisien'].abs()
coef_df = coef_df.sort_values('Abs_Koefisien', ascending=False)
print(coef_df[['Variabel', 'Koefisien']].to_string(index=False))

# Persamaan lengkap
print("\n" + "-"*70)
print("📝 PERSAMAAN MODEL:")
print("-"*70)
equation = f"Harga = {model.intercept_:.2f}"
for var, coef in zip(independent_vars, model.coef_):
    sign = ' +' if coef >= 0 else ' '
    equation += f"{sign} {coef:.2f}×{var}"
print(equation)

# Interpretasi
print("\n" + "-"*70)
print("💡 INTERPRETASI KOEFISIEN:")
print("-"*70)
for var, coef in zip(independent_vars, model.coef_):
    if coef > 0:
        print(f"  • {var:20s}: +Rp {abs(coef):6.2f} juta per unit")
    else:
        print(f"  • {var:20s}: -Rp {abs(coef):6.2f} juta per unit")

# ============================================
# 8. PREDIKSI
# ============================================

print("\n" + "="*70)
print("TAHAP 6: MELAKUKAN PREDIKSI")
print("="*70)

print("\n[PROSES] Memprediksi data training...")
y_train_pred = model.predict(X_train)

print("[PROSES] Memprediksi data testing...")
y_test_pred = model.predict(X_test)

print("\n✓ Prediksi selesai!")

# ============================================
# 9. EVALUASI MODEL
# ============================================

print("\n" + "="*70)
print("TAHAP 7: EVALUASI PERFORMA MODEL")
print("="*70)

# Metrik untuk Training Set
r2_train = r2_score(y_train, y_train_pred)
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
mae_train = mean_absolute_error(y_train, y_train_pred)

# Metrik untuk Testing Set
r2_test = r2_score(y_test, y_test_pred)
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
mae_test = mean_absolute_error(y_test, y_test_pred)

print("\n📈 PERFORMA TRAINING SET:")
print("-"*70)
print(f"  R² Score        : {r2_train:.4f} ({r2_train*100:.2f}%)")
print(f"  RMSE            : Rp {rmse_train:.2f} juta")
print(f"  MAE             : Rp {mae_train:.2f} juta")

print("\n📊 PERFORMA TESTING SET:")
print("-"*70)
print(f"  R² Score        : {r2_test:.4f} ({r2_test*100:.2f}%)")
print(f"  RMSE            : Rp {rmse_test:.2f} juta")
print(f"  MAE             : Rp {mae_test:.2f} juta")

# Adjusted R²
n = len(y_train)
k = len(independent_vars)
adj_r2_train = 1 - (1 - r2_train) * (n - 1) / (n - k - 1)

print(f"\n🎯 Adjusted R² (Training): {adj_r2_train:.4f}")

# Interpretasi
print("\n" + "-"*70)
print("💬 INTERPRETASI:")
print("-"*70)
print(f"  Model dapat menjelaskan {r2_test*100:.1f}% variasi harga rumah")
print(f"  Rata-rata error prediksi: Rp {mae_test:.2f} juta")

# ============================================
# 10. VISUALISASI HASIL
# ============================================

print("\n" + "="*70)
print("TAHAP 8: MEMBUAT VISUALISASI HASIL")
print("="*70)

# Figure 4: Actual vs Predicted
print("\n[4/5] Membuat grafik actual vs predicted...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Training Set
axes[0].scatter(y_train, y_train_pred, alpha=0.6, color='steelblue')
axes[0].plot([y_train.min(), y_train.max()], 
             [y_train.min(), y_train.max()], 
             'r--', lw=2, label='Perfect Prediction')
axes[0].set_xlabel('Harga Aktual (juta Rp)', fontweight='bold')
axes[0].set_ylabel('Harga Prediksi (juta Rp)', fontweight='bold')
axes[0].set_title(f'Training Set\nR² = {r2_train:.4f}', fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Testing Set
axes[1].scatter(y_test, y_test_pred, alpha=0.6, color='orange')
axes[1].plot([y_test.min(), y_test.max()], 
             [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
axes[1].set_xlabel('Harga Aktual (juta Rp)', fontweight='bold')
axes[1].set_ylabel('Harga Prediksi (juta Rp)', fontweight='bold')
axes[1].set_title(f'Testing Set\nR² = {r2_test:.4f}', fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('04_actual_vs_predicted.png', dpi=300, bbox_inches='tight')
plt.close()
print("    ✓ Disimpan: 04_actual_vs_predicted.png")

# Figure 5: Feature Importance
print("[5/5] Membuat grafik feature importance...")
plt.figure(figsize=(10, 6))
coef_sorted = coef_df.sort_values('Koefisien')
colors = ['red' if x < 0 else 'green' for x in coef_sorted['Koefisien']]
plt.barh(coef_sorted['Variabel'], coef_sorted['Koefisien'], color=colors, alpha=0.7)
plt.xlabel('Koefisien', fontweight='bold', fontsize=12)
plt.title('Pengaruh Setiap Variabel terhadap Harga', fontweight='bold', fontsize=14, pad=20)
plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('05_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("    ✓ Disimpan: 05_feature_importance.png")

print("\n✓✓✓ SEMUA VISUALISASI BERHASIL DIBUAT! ✓✓✓")

# ============================================
# 11. CONTOH PREDIKSI RUMAH BARU
# ============================================

print("\n" + "="*70)
print("TAHAP 9: CONTOH PREDIKSI RUMAH BARU")
print("="*70)

# Contoh rumah baru
rumah_baru = pd.DataFrame({
    'Luas_Tanah': [200, 300, 150],
    'Luas_Bangunan': [120, 180, 90],
    'Kamar_Tidur': [3, 4, 2],
    'Kamar_Mandi': [2, 3, 1],
    'Jarak_ke_Kota': [5.0, 10.0, 3.0],
    'Umur_Bangunan': [5, 10, 0]
})

print("\n🏠 DATA RUMAH BARU:")
print("-"*70)
print(rumah_baru.to_string(index=False))

# Prediksi
prediksi = model.predict(rumah_baru)

print("\n💰 HASIL PREDIKSI HARGA:")
print("-"*70)
for i, (harga, row) in enumerate(zip(prediksi, rumah_baru.itertuples()), 1):
    print(f"Rumah {i}: Rp {harga:,.2f} juta")
    print(f"         (LT: {row.Luas_Tanah}m², LB: {row.Luas_Bangunan}m², "
          f"KT: {row.Kamar_Tidur}, KM: {row.Kamar_Mandi})")

# ============================================
# 12. EXPORT HASIL
# ============================================

print("\n" + "="*70)
print("TAHAP 10: EXPORT HASIL")
print("="*70)

print("\n[PROSES] Menyimpan hasil ke file CSV...")

# Export hasil prediksi
hasil_df = pd.DataFrame({
    'Harga_Aktual': y_test.values,
    'Harga_Prediksi': y_test_pred,
    'Residual': y_test.values - y_test_pred,
    'Abs_Error': abs(y_test.values - y_test_pred)
})
hasil_df.to_csv('hasil_prediksi.csv', index=False)
print("  ✓ hasil_prediksi.csv")

# Export koefisien model
coef_df[['Variabel', 'Koefisien']].to_csv('koefisien_model.csv', index=False)
print("  ✓ koefisien_model.csv")

# Export metrik evaluasi
metrik = {
    'Metrik': ['R² Score', 'RMSE', 'MAE', 'Adjusted R²'],
    'Training': [r2_train, rmse_train, mae_train, adj_r2_train],
    'Testing': [r2_test, rmse_test, mae_test, '-']
}
metrik_df = pd.DataFrame(metrik)
metrik_df.to_csv('metrik_evaluasi.csv', index=False)
print("  ✓ metrik_evaluasi.csv")

# ============================================
# 13. RINGKASAN AKHIR
# ============================================

print("\n" + "="*70)
print("🎉 RINGKASAN PROGRAM")
print("="*70)

print(f"\n📊 Dataset:")
print(f"  • Total sampel      : {len(df)}")
print(f"  • Training set      : {len(X_train)} sampel")
print(f"  • Testing set       : {len(X_test)} sampel")

print(f"\n🎯 Performa Model (Testing Set):")
print(f"  • R² Score          : {r2_test:.4f} ({r2_test*100:.2f}%)")
print(f"  • RMSE              : Rp {rmse_test:.2f} juta")
print(f"  • MAE               : Rp {mae_test:.2f} juta")

print(f"\n🔝 Top 3 Variabel Paling Berpengaruh:")
top_3 = coef_df.head(3)
for i, row in enumerate(top_3.itertuples(), 1):
    print(f"  {i}. {row.Variabel:20s}: {row.Koefisien:+7.2f}")

print(f"\n📁 File Output yang Dihasilkan:")
output_files = [
    'data_harga_rumah.csv',
    '01_distribusi_variabel.png',
    '02_correlation_matrix.png',
    '03_scatter_plots.png',
    '04_actual_vs_predicted.png',
    '05_feature_importance.png',
    'hasil_prediksi.csv',
    'koefisien_model.csv',
    'metrik_evaluasi.csv'
]
for i, file in enumerate(output_files, 1):
    print(f"  {i:2d}. {file}")

print("\n" + "="*70)
print("✓✓✓ PROGRAM SELESAI DIJALANKAN! ✓✓✓")
print("="*70)
print("\nSemua output telah disimpan di direktori yang sama dengan script ini.")
print("Silakan cek file-file .png untuk visualisasi dan .csv untuk data.")
print("\nTerima kasih telah menggunakan program ini! 🙏")
print("="*70 + "\n")