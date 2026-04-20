# Student Dropout Prediction using Machine Learning Ensemble

Proyek kolaboratif untuk memprediksi tingkat dropout siswa menggunakan **Multi-Layer Perceptron (MLP)** dan berbagai teknik **ensemble machine learning**. Proyek ini menggabungkan multiple models dengan meta-learner untuk mencapai akurasi maksimal dalam prediksi status siswa (Graduate, Dropout, atau Enrolled).


## 🎯 Deskripsi Proyek

Proyek ini mengembangkan sistem prediksi berbasis machine learning untuk mengidentifikasi siswa yang berisiko tinggi untuk dropout. Dengan menggunakan data akademik dan demografis siswa, model dapat memprediksi statusnya dengan akurasi tinggi.

### Tujuan Utama:
- ✅ Mengidentifikasi pola yang terkait dengan dropout siswa
- ✅ Membangun model prediktif dengan akurasi target **≥90%**
- ✅ Membandingkan berbagai arsitektur ensemble untuk performa optimal
- ✅ Mengimplementasikan pipeline machine learning yang robust

## 👥 Tim Pengembang

| No. | Nama | Role |
|-----|------|------|
| 1 | Raphael | Feature Selection & Experiment 1 |
| 2 | Dian | Feature Selection & Experiment 2 |
| 3 | Bintang | Feature Selection & Experiment 3 |
| 4 | Jofran | Feature Selection & Experiment 4 |
| 5 | Rinaldi | Feature Selection & Experiment 5 |
| 6 | Syahrul | Feature Selection & Experiment 6 |
| 7 | Alfito | Advanced Feature Selection & Experiment 7 |

**Institusi:** Universitas Teknologi Yogyakarta (UTY)

## 🏆 Hasil Akhir

| Model | Akurasi | Precision | Recall | F1 Score |
|-------|---------|-----------|--------|----------|
| Model Asli (Baseline) | 77.79% | 0.7313 | 0.6714 | 0.6754 |
| MLP Improved | 75.23% | 0.7564 | 0.7523 | 0.7487 |
| Voting Classifier | 81.11% | 0.8139 | 0.8111 | 0.8109 |
| **Stacking (6 Base Learners)** ⭐ | **81.62%** | **0.8209** | **0.8162** | **0.8165** |

**Peningkatan:** +3.84% dari baseline model

## 💻 Teknologi yang Digunakan

### Framework & Libraries:
- **Python 3.9+** - Programming language
- **scikit-learn** - Machine learning framework
- **pandas** - Data manipulation & analysis
- **NumPy** - Numerical computing
- **Matplotlib & Seaborn** - Data visualization
- **imbalanced-learn** - SMOTE for class balancing
- **kagglehub** - Dataset loading

### Machine Learning Techniques:
- Multi-Layer Perceptron (MLP)
- Random Forest
- Gradient Boosting
- Extra Trees
- Support Vector Machine (SVM)
- AdaBoost
- Ensemble Methods (Voting, Stacking)
- SMOTE (Synthetic Minority Over-sampling)
- Cross-Validation & Stratification

## 📁 Struktur Proyek

```
Multi Layer Perceptron/
├── MLP.ipynb                    # Main notebook dengan semua eksperimen
├── README.md                    # Dokumentasi proyek (file ini)
├── student_dropout.csv          # Dataset asli (4,424 records)
├── data_percobaan.csv           # Hasil eksplorasi arsitektur (852 configs)
├── df_eksperimen_1.csv          # Hasil Eksperimen 1 (Raphael)
├── df_eksperimen_2.csv          # Hasil Eksperimen 2 (Dian)
├── df_eksperimen_3.csv          # Hasil Eksperimen 3 (Bintang)
├── df_eksperimen_4.csv          # Hasil Eksperimen 4 (Jofran)
├── df_eksperimen_5.csv          # Hasil Eksperimen 5 (Rinaldi)
├── df_eksperimen_6.csv          # Hasil Eksperimen 6 (Syahrul)
├── df_eksperimen_7.csv          # Hasil Eksperimen 7 (Alfito)
└── df_semua_models.csv          # Perbandingan final semua model
```

## 📦 Instalasi

### Prasyarat:
- Python 3.9 atau lebih tinggi
- pip atau conda package manager

### Setup Environment:

```bash
# Clone repository
git clone https://github.com/utay-mlp-team/student-dropout-prediction.git
cd student-dropout-prediction

# Buat virtual environment
python -m venv venv

# Aktivasi virtual environment
# Di Windows:
venv\Scripts\activate
# Di macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements:
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
imbalanced-learn>=0.8.0
matplotlib>=3.4.0
seaborn>=0.11.0
kagglehub>=0.1.0
jupyter>=1.0.0
```

## 🚀 Penggunaan

### Menjalankan Notebook:

```bash
# Buka Jupyter Notebook
jupyter notebook MLP.ipynb
```

### Struktur Notebook:

1. **Section 1-3**: Data Loading & Preprocessing
   - Load dataset dari Kaggle
   - Label encoding
   - Normalisasi dengan MinMaxScaler & StandardScaler

2. **Section 4-5**: Hyperparameter Tuning
   - Eksplorasi 852 arsitektur neuron
   - Testing 4 activation functions × 46 learning rates
   - Hasil tersimpan di `data_percobaan.csv`

3. **Section 6**: Feature Selection Experiments
   - 7 eksperimen oleh 7 tim member
   - Masing-masing mencoba kombinasi fitur yang berbeda
   - Hasil disimpan di `df_eksperimen_1.csv` hingga `df_eksperimen_7.csv`

4. **Section 7**: Model Evaluation
   - Confusion matrix untuk 3 konfigurasi data
   - Metrik akurasi, precision, recall, F1 score

5. **Section 8**: Improvement Strategy & Ensemble
   - **SMOTE** untuk menangani class imbalance
   - **Improved MLP** dengan regularization & early stopping
   - **Voting Classifier** (kombinasi 3 model)
   - **Stacking** dengan 6 base learners + meta-learner

### Contoh Penggunaan:

```python
# Load data dan preprocessing
X = df.drop(columns=["Target"])
y = df["Target"]

# Apply SMOTE untuk balance classes
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X, y_encoded)

# Train stacking model
from sklearn.model_selection import cross_val_predict
meta_features_train = np.zeros((X_train.shape[0], 6))

for i, (name, model) in enumerate(base_learners):
    meta_features_train[:, i] = cross_val_predict(
        model, X_train, y_train, cv=5
    )

# Meta-learner
meta_learner = LogisticRegression(max_iter=1000)
meta_learner.fit(meta_features_train, y_train)

# Prediksi
y_pred = meta_learner.predict(meta_features_test)
```

## 📊 Dataset

**Sumber:** [Kaggle - Student Dropout Dataset](https://www.kaggle.com/datasets/youssefemiel/student-dropout)

### Karakteristik Dataset:
- **Total Records:** 4,424 siswa
- **Features:** 36 atribut akademik dan demografis
- **Target Variable:** Status siswa (3 kelas)
  - Graduate: 2,209 (50%)
  - Dropout: 1,421 (32%)
  - Enrolled: 794 (18%)

### Class Distribution (Sebelum SMOTE):
```
Graduate: 2,209 (50.0%)
Dropout:  1,421 (32.1%)
Enrolled:   794 (17.9%)
```

### Class Distribution (Setelah SMOTE):
```
Graduate: 2,209 (33.3%)
Dropout:  2,209 (33.3%)
Enrolled: 2,209 (33.3%)
```

## 🔬 Metodologi

### Phase 1: Data Preparation & Exploration
- Load data dari Kaggle
- Analisis distribusi dan korelasi features
- Stratified train-test split (3 konfigurasi: 50/60/70)

### Phase 2: Architecture Exploration
- Testing 852 neuron configurations (1-4 hidden layers)
- 4 activation functions × 46 learning rates
- Identifikasi best performing architectures

### Phase 3: Feature Selection Experiments
- 7 team member melakukan independent experiments
- Setiap member mencoba kombinasi fitur yang berbeda
- Dokumentasi hasil di CSV files

### Phase 4: Model Optimization
1. **SMOTE** - Handle class imbalance
   - Oversampling minority classes ke level majority class
   - Result: Balanced dataset dengan 6,627 records

2. **Improved MLP** - Advanced hyperparameters
   - Hidden layers: (200, 150, 100)
   - L2 Regularization (alpha=0.0001)
   - Early stopping dengan validation_fraction=0.1
   - Result: 81.11% accuracy

3. **Voting Ensemble** - Kombinasi 3 models
   - MLP + Random Forest + Gradient Boosting
   - Soft voting mechanism
   - Result: 81.11% accuracy

4. **Stacking Ensemble** - 6 base learners + meta-learner
   - Base Learners: MLP, RF, GB, Extra Trees, SVM, AdaBoost
   - Meta-Learner: Logistic Regression
   - Cross-validation untuk generate meta-features
   - Result: **81.62% accuracy** ⭐ BEST

### Phase 5: Evaluation & Comparison
- 5-fold Stratified Cross-Validation
- Comprehensive metrics (Accuracy, Precision, Recall, F1)
- Confusion matrix analysis per class
- Final model ranking

## 📈 Hasil Model

### Best Model: Stacking (6 Base Learners)

**Metrics:**
- **Accuracy:** 81.62%
- **Precision (macro):** 0.8209
- **Recall (macro):** 0.8162
- **F1 Score (macro):** 0.8165

**Per-Class Performance:**
```
Graduate (Class 0):
  Precision: 0.785  |  Recall: 0.765  |  F1: 0.775

Enroll (Class 1):
  Precision: 0.816  |  Recall: 0.816  |  F1: 0.816

Dropout (Class 2):
  Precision: 0.860  |  Recall: 0.867  |  F1: 0.864
```

**Confusion Matrix:**
```
              Predicted
              Graduate  Enroll  Dropout
Actual  Graduate    845       172        87
        Enroll      151       902        52
        Dropout      37        110       958
```

### Key Findings:
- ✅ Model menunjukkan performa seimbang across all classes
- ✅ Stacking outperforms voting dan individual models
- ✅ SMOTE handling class imbalance effectively (+3.84% improvement)
- ✅ L2 regularization + early stopping mencegah overfitting

### Rekomendasi untuk Improvement:
1. **Advanced Meta-Learner**
   - MLP Classifier atau XGBoost sebagai meta-learner
   - Dapat menangkap non-linear relationships

2. **Multi-Level Stacking**
   - Level 0: 6 base learners
   - Level 1: Voting of 3 models
   - Level 2: Final meta-learner

3. **Feature Engineering**
   - Polynomial features
   - Interaction features
   - Domain-specific academic indicators

4. **Outlier Detection & Removal**
   - Isolation Forest atau LOF
   - Hapus suspicious samples

5. **Soft Predictions with predict_proba**
   - Gunakan probability predictions
   - Lebih informative untuk meta-learner

## 🤝 Kontribusi

Proyek ini adalah hasil kolaborasi dari 7 mahasiswa. Untuk berkontribusi:

1. Fork repository
2. Buat feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add some AmazingFeature'`)
4. Push ke branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request


