import os
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


df_path = r'--'
df = pd.read_csv(df_path)

X = df.iloc[:, :-2]
y = df['zt']


lasso = LassoCV(cv=10)
lasso.fit(X, y)


lasso_coefficients = lasso.coef_


selected_features = X.columns[lasso_coefficients != 0]


print("Selected Features after LASSO:")
print(selected_features)


if len(selected_features) > 24:
    selected_features = selected_features[:24]


X_selected = X[selected_features]


T_column = df['Temperature']

last_two_columns = df.iloc[:, -2:]


df_selected = pd.concat([X_selected, T_column, last_two_columns], axis=1)


print(f'\nDataFrame with {len(selected_features)} features after LASSO, including temperature:')
print(df_selected.head())

final_output_path = r'---'
df_selected.to_csv(final_output_path, index=False)

print(f'Reduced data saved successfully to {final_output_path}')

