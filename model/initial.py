
import os
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import pearsonr
from tabpfn import TabPFNRegressor
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use('TkAgg')


train_data_path = r'---'
test_data_path = r'---'
df_train = pd.read_csv(train_data_path)
df_test = pd.read_csv(test_data_path)

X_train = df_train.drop(columns=['formula', 'zt'])
y_train = df_train['zt']

X_test = df_test.drop(columns=['formula', 'zt'])
y_test = df_test['zt']



#X_train_sampled = X_train.sample(n=10000, random_state=42)
#

reg = TabPFNRegressor(device="cuda")


start_train = time.time()
reg.fit(X_train, y_train)
end_train = time.time()
train_time = end_train - start_train

start_pred = time.time()
y_pred_train = reg.predict(X_train)
y_pred_test = reg.predict(X_test)
end_pred = time.time()
predict_time = end_pred - start_pred

train_mse = mean_squared_error(y_train, y_pred_train)
test_mse = mean_squared_error(y_test, y_pred_test)
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
train_corr, _ = pearsonr(y_train, y_pred_train)
test_corr, _ = pearsonr(y_test, y_pred_test)


print(f'train MSE: {train_mse:.4f}, R²: {train_r2:.4f}, c: {train_corr:.4f}')
print(f'test MSE: {test_mse:.4f}, R²: {test_r2:.4f}, c: {test_corr:.4f}')
print(f"train: {train_time:.2f} s")
print(f"test: {predict_time:.2f} s")


plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_train, y_pred_train, alpha=0.6)
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--')
plt.xlabel('Actual ZT')
plt.ylabel('Predicted ZT')
plt.title(f'Training Set (R² = {train_r2:.2f})')

plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred_test, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual ZT')
plt.ylabel('Predicted ZT')
plt.title(f'Test Set (R² = {test_r2:.2f})')

# 保存和显示
plt.tight_layout()
plt.savefig('1-19.png', dpi=600)
plt.savefig('2-19.eps', dpi=600)
plt.show()


