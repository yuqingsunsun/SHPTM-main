
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from tabpfn_extensions.post_hoc_ensembles.sklearn_interface import (
    AutoTabPFNClassifier,
    AutoTabPFNRegressor,
)
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from tabpfn_extensions import TabPFNClassifier, TabPFNRegressor
from tabpfn_extensions.rf_pfn import (
    RandomForestTabPFNClassifier,
    RandomForestTabPFNRegressor,
)

train_data_path = r'--'
test_data_path = r'--'
df_train = pd.read_csv(train_data_path)
df_test = pd.read_csv(test_data_path)

X_train = df_train.drop(columns=['formula', 'zt'])
y_train = df_train['zt']

X_test = df_test.drop(columns=['formula', 'zt'])
y_test = df_test['zt']

tabpfn_subsample_reg = TabPFNRegressor(device="cuda",
    ignore_pretraining_limits=True,  # (bool) Enables ha  ndling datasets beyond pretraining constraints.
    n_estimators=32,  # (int) Number of estimators in the ensemble for robustness.
    inference_config={
        "SUBSAMPLE_SAMPLES": 10000,  # (int) Controls sample subsampling per inference to avoid OOM errors.
    },
)
tabpfn_subsample_reg.fit(X_train, y_train)
y_pred_train = tabpfn_subsample_reg.predict(X_train)
y_pred_test = tabpfn_subsample_reg.predict(X_test)




train_mse = mean_squared_error(y_train, y_pred_train)
test_mse = mean_squared_error(y_test, y_pred_test)
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
train_corr, _ = pearsonr(y_train, y_pred_train)
test_corr, _ = pearsonr(y_test, y_pred_test)

print(f'train MSE: {train_mse:.4f}, R²: {train_r2:.4f}, c: {train_corr:.4f}')
print(f'test MSE: {test_mse:.4f}, R²: {test_r2:.4f}, c: {test_corr:.4f}')

#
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

plt.tight_layout()
plt.savefig('1-19.png', dpi=600)
plt.savefig('2-19.eps', dpi=600)
plt.show()

