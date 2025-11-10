
# -*- coding: utf-8 -*-

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("TkAgg")
plt.rcParams['font.family'] = 'Times New Roman'

from tabpfn_extensions import interpretability
import shap

from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from tabpfn_extensions import TabPFNRegressor, interpretability
from tabpfn_extensions.rf_pfn import RandomForestTabPFNRegressor
import pickle
# ----------------------------
# 0. 
# ----------------------------
save_dir = r"---"
os.makedirs(save_dir, exist_ok=True)

step = 500
max_samples = 3000
algorithm = "permutation"

# ----------------------------
# 1.
# ----------------------------
#
train_data_path = r'---'
test_data_path  = r'---'
df_train = pd.read_csv(train_data_path)
df_test  = pd.read_csv(test_data_path)

X_train = df_train.drop(columns=['formula', 'zt'])
y_train = df_train['zt']
X_test  = df_test.drop(columns=['formula', 'zt'])
y_test  = df_test['zt']

# ----------------------------
# 2.
# ----------------------------
#
pfn = TabPFNRegressor(device="cuda")
#
reg = RandomForestTabPFNRegressor(tabpfn=pfn)
reg.fit(X_train.values, y_train.values)

# ----------------------------
# 3.
# ----------------------------
y_pred = reg.predict(X_test.values)
mse = mean_squared_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)
corr, _ = pearsonr(y_test, y_pred)
print(f"test MSE={mse:.4f}, R²={r2:.4f}, c={corr:.4f}")


# ----------------------------
# 4.
# ----------------------------
all_shap_values = []

n_total = min(max_samples, len(X_test))
print(f"[SHAP] ：{n_total}，batch size：{step}")

for start in range(0, n_total, step):
    end = min(start + step, n_total)
    batch_name = f"shap_{start}_{end}.pkl"
    batch_path = os.path.join(save_dir, batch_name)

    if os.path.exists(batch_path):
        print(f"[SHAP] ：{batch_path}")
        with open(batch_path, "rb") as f:
            shap_batch = pickle.load(f)
    else:
        print(f"[SHAP] ：{start} - {end}")
        X_batch = X_test.iloc[start:end]
        shap_batch = interpretability.shap.get_shap_values(
            estimator=reg,
            test_x=X_batch.values,
            attribute_names=X_batch.columns.tolist(),
            algorithm=algorithm,
        )
        with open(batch_path, "wb") as f:
            pickle.dump(shap_batch, f)
        print(f"[SHAP] ：{batch_path}")

    all_shap_values.append(shap_batch)

# ----------------------------
# 5.
# ----------------------------
all_values = np.concatenate([s.values for s in all_shap_values], axis=0)
all_base_values = np.concatenate([s.base_values for s in all_shap_values], axis=0)
all_data = np.concatenate([s.data for s in all_shap_values], axis=0)
feature_names = all_shap_values[0].feature_names

merged_shap = shap.Explanation(
    values=all_values,
    base_values=all_base_values,
    data=all_data,
    feature_names=feature_names,
)



print(f"：{merged_shap.shape[0]}")


shap_df = pd.DataFrame(merged_shap.data)
duplicates = shap_df.duplicated().sum()
print(f"：{duplicates} / {len(shap_df)}")

if duplicates > 0:
    print("⚠️ ")


plt.figure(figsize=(10, 8))
shap.plots.beeswarm(merged_shap, max_display=19, color='coolwarm', show=False)

for ext in ["png", "jpg", "eps"]:
    plt.savefig(os.path.join(save_dir, f"shap_violin_top19.{ext}"), dpi=600, bbox_inches="tight")

plt.close()
print(f"[SHAP] ：{save_dir}")
