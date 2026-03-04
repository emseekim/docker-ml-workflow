"""
train.py - 학생 성적 예측 모델 학습 스크립트
=============================================
연구자 1의 역할:
  - train.csv 로드
  - 전처리 (Extracurricular Activities: Yes/No → 1/0)
  - LinearRegression vs RandomForest RMSE 비교
  - 최종 모델 model.pkl 저장
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import pickle
import os

# ─────────────────────────────────────────
# 1. 데이터 로드
# ─────────────────────────────────────────
print("=" * 50)
print("  학생 성적 예측 모델 학습 시작")
print("=" * 50)

DATA_PATH  = '/app/train.csv'
MODEL_PATH = '/app/model.pkl'

print(f"\n[1] 데이터 로드: {DATA_PATH}")
train = pd.read_csv(DATA_PATH)
print(f"    shape: {train.shape}")

# ─────────────────────────────────────────
# 2. 전처리
# ─────────────────────────────────────────
print("\n[2] 전처리")
train['Extracurricular Activities'] = train['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
print("    Extracurricular Activities: Yes→1, No→0 변환 완료")

FEATURES = [
    'Hours Studied',
    'Previous Scores',
    'Extracurricular Activities',
    'Sleep Hours',
    'Sample Question Papers Practiced'
]
TARGET = 'Performance Index'

X = train[FEATURES]
y = train[TARGET]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"    Train: {X_train.shape}, Val: {X_val.shape}")

# ─────────────────────────────────────────
# 3. 모델 학습 및 RMSE 비교
# ─────────────────────────────────────────
print("\n[3] 모델 학습 및 RMSE 비교")

# LinearRegression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_rmse = np.sqrt(mean_squared_error(y_val, lr.predict(X_val)))
lr_r2   = lr.score(X_val, y_val)
print(f"    LinearRegression  → RMSE: {lr_rmse:.4f}, R²: {lr_r2:.4f}")

# RandomForest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_rmse = np.sqrt(mean_squared_error(y_val, rf.predict(X_val)))
rf_r2   = rf.score(X_val, y_val)
print(f"    RandomForest      → RMSE: {rf_rmse:.4f}, R²: {rf_r2:.4f}")

# ─────────────────────────────────────────
# 4. 최종 모델 선택
# ─────────────────────────────────────────
print("\n[4] 최종 모델 선택")
if lr_rmse <= rf_rmse:
    best_model = lr
    best_name  = 'LinearRegression'
    best_rmse  = lr_rmse
else:
    best_model = rf
    best_name  = 'RandomForest'
    best_rmse  = rf_rmse

print(f"    ✅ 선택: {best_name} (RMSE: {best_rmse:.4f})")

# 전체 데이터로 재학습
best_model.fit(X, y)
print("    전체 데이터로 재학습 완료")

# ─────────────────────────────────────────
# 5. 모델 저장
# ─────────────────────────────────────────
print(f"\n[5] 모델 저장: {MODEL_PATH}")
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(best_model, f)
print(f"    ✅ model.pkl 저장 완료")

print("\n" + "=" * 50)
print("  학습 완료!")
print("=" * 50)
