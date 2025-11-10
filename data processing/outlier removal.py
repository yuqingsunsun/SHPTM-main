import os
import pandas as pd
from cbfv.composition import generate_features
import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import pearsonr
from tabpfn import TabPFNRegressor
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use('TkAgg')
# ========== 1.  ==========
PATH = r'--'
df_path = os.path.join(PATH, '--')
df = pd.read_csv(df_path)
#rename_dict = {'zt': 'target'}
#df = df.rename(columns=rename_dict)
#X_unscaled, y, formulae_train, skipped_train = generate_features(df, elem_prop='Magpie', drop_duplicates=False, extend_features=True, sum_feat=True)

'''features = ['avg_AtomicWeight', 'mode_NdValence', 'avg_GSvolume_pa', 'Temperature',
       'avg_CovalentRadius', 'dev_CovalentRadius', 'mode_NUnfilled',
       'range_NsValence', 'range_Row', 'min_Column', 'mode_SpaceGroupNumber',
       'min_Row', 'avg_MendeleevNumber', 'avg_NfUnfilled',
       'max_MendeleevNumber', 'range_NValence', 'mode_NValence',
       'avg_NdValence', 'avg_SpaceGroupNumber', 'avg_NpValence', 'avg_Column',
       'min_GSvolume_pa', 'sum_NdValence', 'max_NValence',
       'min_Electronegativity', 'dev_MeltingT', 'min_NpUnfilled',
       'range_NfUnfilled', 'range_NdValence', 'max_AtomicWeight',
       'range_SpaceGroupNumber', 'dev_Electronegativity', 'range_Number',
       'max_Row', 'sum_NsUnfilled', 'mode_MeltingT', 'range_Electronegativity',
       'max_Number', 'mode_NsUnfilled', 'dev_NpUnfilled',
       'mode_CovalentRadius', 'min_SpaceGroupNumber', 'min_NdValence',
       'range_CovalentRadius', 'avg_MeltingT', 'avg_NdUnfilled',
       'dev_NfUnfilled', 'mode_GSvolume_pa',
       'min_MeltingT', 'range_NpValence', 'avg_Electronegativity',
       'range_Column', 'dev_NfValence', 'dev_GSbandgap', 'sum_NValence',
       'range_NfValence', 'min_CovalentRadius', 'avg_NpUnfilled',
       'mode_Number', 'sum_GSvolume_pa', 'range_AtomicWeight', 'avg_NValence',
       'dev_NValence', 'avg_GSbandgap', 'dev_MendeleevNumber', 'dev_Number',
       'sum_NpValence', 'max_NUnfilled', 'max_CovalentRadius',
       'range_NpUnfilled', 'range_GSvolume_pa', 'min_NUnfilled',
       'min_NValence', 'mode_MendeleevNumber','max_GSvolume_pa']'''
# ========== 2.==========
features = df.drop(columns=['formula', 'zt']).columns
y = df['zt']
#X_unscaled = X_unscaled[features]
df2 = df.copy()
#df2 = X_unscaled.copy()
#df2['formula'] = df['formula']
#df2['zt'] = y

# ========== 3.==========
def random_splitting_data(data_grid, random_seed=10, num_splits=10, split_ratio=0.1):
    np.random.seed(random_seed)
    unique_formulae = list(data_grid['formula'].unique())
    total_formulae = len(unique_formulae)

    # 打乱顺序
    np.random.shuffle(unique_formulae)

    samples_per_set = int(round(split_ratio * total_formulae))
    split_formulae_list = []

    start_idx = 0
    for i in range(num_splits):

        if i == num_splits - 1:
            end_idx = total_formulae
        else:
            end_idx = start_idx + samples_per_set

        subset = unique_formulae[start_idx:end_idx]
        split_formulae_list.append(subset)
        start_idx = end_idx


    for i, formulas in enumerate(split_formulae_list, 1):
        print(f'Number of formulas in set {i}: {len(formulas)}')


    split_dfs = []
    for i, formulas in enumerate(split_formulae_list, 1):
        df_subset = data_grid[data_grid['formula'].isin(formulas)].copy()
        split_dfs.append(df_subset)
        print(f'Set {i} shape: {df_subset.shape}')


    print('\nCheck intersection between datasets:')
    for i in range(num_splits):
        for j in range(i + 1, num_splits):
            set_i_formulas = set(split_formulae_list[i])
            set_j_formulas = set(split_formulae_list[j])
            common = set_i_formulas.intersection(set_j_formulas)
            print(f'Sets {i + 1} & {j + 1} common formulas: {len(common)}')

    return split_dfs

# ========== 4 ==========
all_datasets = random_splitting_data(df2, random_seed=10, num_splits=10, split_ratio=0.1)


# ========== 5 ==========

r2_list = []
mae_list = []
rmse_list = []
all_results = []
for i in range(10):
    print(f'\nFold {i + 1}:')


    test_df = all_datasets[i]


    train_df = pd.concat([all_datasets[j] for j in range(10) if j != i])


    X_train = train_df[features]
    y_train = train_df['zt']
    X_test = test_df[features]
    y_test = test_df['zt']


    model = TabPFNRegressor(device="cuda")
    if len(X_train) > 10000:
        sample_idx = np.random.choice(len(X_train), 10000, replace=False)
        X_train_sampled = X_train.iloc[sample_idx]
        y_train_sampled = y_train.iloc[sample_idx]
    else:
        X_train_sampled = X_train
        y_train_sampled = y_train
    model.fit(X_train_sampled, y_train_sampled)
    #model.fit(X_train, y_train)


    y_pred = model.predict(X_test)


    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f'R²: {r2:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}')
    r2_list.append(r2)
    mae_list.append(mae)
    rmse_list.append(rmse)


    fold_result = pd.DataFrame({
        'formula': test_df['formula'].values,
        'y_true': y_test.values,
        'y_pred': y_pred,
        'fold': i + 1,
        'abs_error': np.abs(y_test.values - y_pred)
    })
    all_results.append(fold_result)

print('\n=== 10-Fold CV Performance ===')
print(f'Average R²: {np.mean(r2_list):.4f} ± {np.std(r2_list):.4f}')
print(f'Average MAE: {np.mean(mae_list):.4f} ± {np.std(mae_list):.4f}')
print(f'Average RMSE: {np.mean(rmse_list):.4f} ± {np.std(rmse_list):.4f}')

# ========== 6 ==========
final_result_df = pd.concat(all_results, ignore_index=True)
save_path = r'--'
final_result_df.to_csv(save_path, index=False)
print(f'\n✅ {save_path}')