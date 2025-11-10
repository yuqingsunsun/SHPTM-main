import os
import pandas as pd


df_path = r'--'
df = pd.read_csv(df_path)

df_first_155_columns = df.iloc[:, :155]

correlation_matrix = df_first_155_columns.corr(method='pearson')


print('Pearson Correlation Matrix (First 155 Columns):')
print(correlation_matrix)

output_path = r'--'

high_correlation = correlation_matrix.abs() > 0.9

to_drop = set()

for i in range(len(correlation_matrix.columns)):
    for j in range(i):
        if high_correlation.iloc[i, j]:
            colname = correlation_matrix.columns[i]
            to_drop.add(colname)


df_cleaned = df_first_155_columns.drop(columns=to_drop)

last_two_columns = df.iloc[:, -2:]

df_final = pd.concat([df_cleaned, last_two_columns], axis=1)


print(f'\nCleaned DataFrame (after removing redundant descriptors):')
print(df_final.head())


cleaned_output_path = r'--'
df_final.to_csv(cleaned_output_path, index=False)

print(f'Cleaned data saved successfully to {cleaned_output_path}')

print(f'Pearson Correlation Matrix saved successfully to {output_path}')

