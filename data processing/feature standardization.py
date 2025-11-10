import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

df_path = os.path.join(r'--')

df = pd.read_csv(df_path)


print('Original DataFrame column names:')
print(df.columns)


X = df.iloc[:, :155]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_scaled = X_scaled.astype('float64')


df.iloc[:, :155] = X_scaled


print('\nData after scaling the first 155 columns:')
print(df.head())


output_path = r'---'
df.to_csv(output_path, index=False)

print(f'Data saved successfully to {output_path}!')

