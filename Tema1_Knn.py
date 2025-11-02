# Importarea bibliotecilor necesare
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Setarea stilului pentru grafice
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# SECTIUNEA 1: INCARCAREA SI PREPROCESAREA DATELOR
# ============================================================================

print("="*80)
print("STUDIU DE CAZ: DETERMINAREA OPTIMALA A VALORII LUI k IN kNN")
print("="*80)

# Incarcarea datelor
df = pd.read_csv('car_data.csv')

print(f"\nDataset: {df.shape[0]} observatii, {df.shape[1]} caracteristici")
print("\nPrimele randuri:")
print(df.head())

# Curatarea datelor
df_clean = df.dropna()
print(f"\nDupa eliminarea valorilor lipsa: {df_clean.shape[0]} observatii")

# Encodarea variabilelor categorice
categorical_columns = df_clean.select_dtypes(include=['object']).columns
for col in categorical_columns:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col].astype(str))

# Cream variabila tinta: categorii de eficienta
df_clean['mpg_category'] = pd.cut(df_clean['city_mpg'], 
                                    bins=[0, 20, 25, float('inf')],
                                    labels=['Low', 'Medium', 'High'])

le_target = LabelEncoder()
y = le_target.fit_transform(df_clean['mpg_category'])

print("\nDistributia categoriilor de eficienta:")
print(df_clean['mpg_category'].value_counts())

# Selectarea caracteristicilor
features_to_exclude = ['city_mpg', 'highway_mpg', 'mpg_category']
X = df_clean[[col for col in df_clean.columns if col not in features_to_exclude]]

print(f"\nCaracteristici utilizate: {X.shape[1]}")

# ============================================================================
# SECTIUNEA 2: IMPARTIREA SI NORMALIZAREA DATELOR
# ============================================================================

# Impartirea datelor: 70% training, 15% validation, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42)

print(f"\nTraining: {X_train.shape[0]}, Validation: {X_val.shape[0]}, Test: {X_test.shape[0]}")

# Normalizarea datelor este esentiala pentru kNN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# ============================================================================
# SECTIUNEA 3: METODA 1 - ALEGEREA ARBITRARA A LUI k (METODA STANDARD)
# ============================================================================

print("\n" + "="*80)
print("METODA 1: ALEGEREA ARBITRARA A LUI k (ABORDARE STANDARD)")
print("="*80)

# Testam cateva valori comune pentru k
k_values_standard = [1, 3, 5, 7, 10, 15]
results_standard = []

print("\nTestarea valorilor arbitrare de k:")
for k in k_values_standard:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    
    acc_train = knn.score(X_train_scaled, y_train)
    acc_val = knn.score(X_val_scaled, y_val)
    
    results_standard.append({
        'k': k,
        'accuracy_train': acc_train,
        'accuracy_val': acc_val,
        'gap': acc_train - acc_val
    })
    
    print(f"k={k:2d} -> Train: {acc_train:.4f}, Val: {acc_val:.4f}, Gap: {acc_train-acc_val:.4f}")

# Alegem k=5 ca valoare standard arbitrara
knn_standard = KNeighborsClassifier(n_neighbors=5)
knn_standard.fit(X_train_scaled, y_train)
y_pred_standard = knn_standard.predict(X_test_scaled)
acc_standard = accuracy_score(y_test, y_pred_standard)

print(f"\n*** METODA STANDARD: k=5 (alegere arbitrara) ***")
print(f"Accuracy pe test set: {acc_standard:.4f}")

# ============================================================================
# SECTIUNEA 4: METODA 2 - CROSS-VALIDATION (METODA SISTEMATICA)
# ============================================================================

print("\n" + "="*80)
print("METODA 2: CROSS-VALIDATION PENTRU DETERMINAREA OPTIMA A LUI k")
print("="*80)

# Testam un range mai larg de valori pentru k
k_range = range(1, 31)
cv_scores = []

print("\nCalcularea scorurilor prin 5-fold cross-validation...")
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring='accuracy')
    cv_scores.append(scores.mean())

# Identificam valoarea optima de k
optimal_k = k_range[np.argmax(cv_scores)]
optimal_score = max(cv_scores)

print(f"\nValoarea optima: k={optimal_k} (CV Score: {optimal_score:.4f})")

# Antrenam modelul cu k optim
knn_cv = KNeighborsClassifier(n_neighbors=optimal_k)
knn_cv.fit(X_train_scaled, y_train)
y_pred_cv = knn_cv.predict(X_test_scaled)
acc_cv = accuracy_score(y_test, y_pred_cv)

print(f"\n*** METODA CROSS-VALIDATION: k={optimal_k} (optimizat) ***")
print(f"Accuracy pe test set: {acc_cv:.4f}")

# ============================================================================
# SECTIUNEA 5: COMPARATIE VIZUALA INTRE METODE
# ============================================================================

print("\n" + "="*80)
print("VIZUALIZARI COMPARATIVE")
print("="*80)

# Figura 1: Evolutia performantei in functie de k
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Subplot 1: Metoda standard - overfitting
df_standard = pd.DataFrame(results_standard)
axes[0].plot(df_standard['k'], df_standard['accuracy_train'], 
             marker='o', label='Training', linewidth=2.5, markersize=8)
axes[0].plot(df_standard['k'], df_standard['accuracy_val'], 
             marker='s', label='Validation', linewidth=2.5, markersize=8)
axes[0].axvline(x=5, color='red', linestyle='--', linewidth=2, label='k=5 (standard)')
axes[0].set_xlabel('Valoarea lui k', fontsize=13)
axes[0].set_ylabel('Accuracy', fontsize=13)
axes[0].set_title('Metoda Standard: Analiza Overfitting', fontsize=15, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# Subplot 2: Cross-validation - determinare optima
axes[1].plot(list(k_range), cv_scores, marker='o', linewidth=2.5, 
             markersize=6, color='green', label='CV Score')
axes[1].axvline(x=optimal_k, color='red', linestyle='--', linewidth=2, 
                label=f'k optim = {optimal_k}')
axes[1].axhline(y=optimal_score, color='orange', linestyle=':', linewidth=2, alpha=0.7)
axes[1].set_xlabel('Valoarea lui k', fontsize=13)
axes[1].set_ylabel('CV Accuracy Score', fontsize=13)
axes[1].set_title('Cross-Validation: Determinarea k Optim', fontsize=15, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparatie_metode_determinare_k.png', dpi=300, bbox_inches='tight')
plt.show()

# Figura 2: Comparatie finala accuracy
fig, ax = plt.subplots(figsize=(10, 6))

methods = ['Standard\n(k=5)', f'Cross-Validation\n(k={optimal_k})']
accuracies = [acc_standard, acc_cv]
colors = ['lightcoral', 'lightgreen']

bars = ax.bar(methods, accuracies, color=colors, edgecolor='black', linewidth=2, width=0.6)
ax.set_ylabel('Accuracy pe Test Set', fontsize=13)
ax.set_title('Comparatie Finala: Metoda Standard vs Cross-Validation', 
             fontsize=15, fontweight='bold')
ax.set_ylim([min(accuracies) - 0.05, max(accuracies) + 0.05])

# Adaugam valorile pe bare
for i, (bar, val) in enumerate(zip(bars, accuracies)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
            f'{val:.4f}', ha='center', va='bottom', fontsize=14, fontweight='bold')

# Adaugam diferenta procentuala
improvement = ((acc_cv - acc_standard) / acc_standard) * 100
ax.text(0.5, max(accuracies) - 0.02, 
        f'Imbunatatire: {improvement:+.2f}%',
        ha='center', fontsize=12, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('comparatie_accuracy_final.png', dpi=300, bbox_inches='tight')
plt.show()

# Figura 3: Matrici de confuzie
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Matrice pentru metoda standard
cm_standard = confusion_matrix(y_test, y_pred_standard)
sns.heatmap(cm_standard, annot=True, fmt='d', cmap='Reds', ax=axes[0], 
            xticklabels=['Low', 'Medium', 'High'],
            yticklabels=['Low', 'Medium', 'High'])
axes[0].set_title(f'Standard (k=5)\nAccuracy: {acc_standard:.4f}', 
                  fontsize=13, fontweight='bold')
axes[0].set_ylabel('Valori Reale', fontsize=12)
axes[0].set_xlabel('Valori Prezise', fontsize=12)

# Matrice pentru cross-validation
cm_cv = confusion_matrix(y_test, y_pred_cv)
sns.heatmap(cm_cv, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['Low', 'Medium', 'High'],
            yticklabels=['Low', 'Medium', 'High'])
axes[1].set_title(f'Cross-Validation (k={optimal_k})\nAccuracy: {acc_cv:.4f}', 
                  fontsize=13, fontweight='bold')
axes[1].set_ylabel('Valori Reale', fontsize=12)
axes[1].set_xlabel('Valori Prezise', fontsize=12)

plt.tight_layout()
plt.savefig('matrici_confuzie.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# SECTIUNEA 6: RAPOARTE DETALIATE
# ============================================================================

print("\n" + "="*80)
print("RAPOARTE DETALIATE DE CLASIFICARE")
print("="*80)

print("\n--- METODA STANDARD (k=5) ---")
print(classification_report(y_test, y_pred_standard, 
                           target_names=['Low', 'Medium', 'High']))

print("\n--- METODA CROSS-VALIDATION (k={}) ---".format(optimal_k))
print(classification_report(y_test, y_pred_cv, 
                           target_names=['Low', 'Medium', 'High']))

# ============================================================================
# SECTIUNEA 7: ANALIZA BIAS-VARIANCE TRADEOFF
# ============================================================================

print("\n" + "="*80)
print("ANALIZA BIAS-VARIANCE TRADEOFF")
print("="*80)

# Analizam gap-ul intre training si validation
gaps = [r['gap'] for r in results_standard]
print("\nGap-ul Training-Validation pentru diferite valori de k:")
for r in results_standard:
    status = "OVERFITTING" if r['gap'] > 0.1 else "ECHILIBRAT" if r['gap'] < 0.05 else "NORMAL"
    print(f"k={r['k']:2d}: gap={r['gap']:.4f} -> {status}")

# Vizualizare Bias-Variance
plt.figure(figsize=(12, 6))
plt.plot(df_standard['k'], df_standard['gap'], marker='o', linewidth=2.5, 
         markersize=10, color='purple')
plt.axhline(y=0.1, color='red', linestyle='--', linewidth=2, label='Prag overfitting')
plt.axhline(y=0.05, color='green', linestyle='--', linewidth=2, label='Zona optima')
plt.xlabel('Valoarea lui k', fontsize=13)
plt.ylabel('Gap (Training - Validation)', fontsize=13)
plt.title('Analiza Overfitting: Gap Training-Validation', fontsize=15, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('bias_variance_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# SECTIUNEA 8: EXPORTAREA REZULTATELOR
# ============================================================================

# Salvam rezultatele comparative
results_df = pd.DataFrame({
    'Metoda': ['Standard (k=5)', f'Cross-Validation (k={optimal_k})'],
    'k_utilizat': [5, optimal_k],
    'Accuracy': [acc_standard, acc_cv],
    'Imbunatatire_%': [0, improvement]
})

results_df.to_csv('rezultate_comparative_knn.csv', index=False)
print("\n" + "="*80)
print("REZULTATE SALVATE")
print("="*80)
print(results_df.to_string(index=False))