import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from collections import OrderedDict

df_path = os.path.join(r'---')


df = pd.read_csv(df_path)


print('DataFrame column names before renaming:')
print(df.columns)


rename_dict = {'zt': 'target'}
df = df.rename(columns=rename_dict)


print('\nDataFrame column names after renaming:')
print(df.columns)


from cbfv.composition import generate_features


X_unscaled, y, formulae_train, skipped_train = generate_features(
    df, elem_prop='Magpie', drop_duplicates=False, extend_features=True, sum_feat=True
)


print('Generated features:')
print(X_unscaled.columns)


df2 = X_unscaled.copy()
df2['formula'] = df['formula']
df2['zt'] = y

print('df2 with all features:')
print(df2.head())


output_path = r'---'
df2.to_csv(output_path, index=False)

print(f'Data saved successfully to {output_path}!')
