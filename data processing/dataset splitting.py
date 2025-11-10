import os
import numpy as np
import pandas as pd


df_path = os.path.join(r'--')
df = pd.read_csv(df_path)

unique_formulae = df['formula'].unique()
print(f'{len(unique_formulae)} unique compositions')


np.random.seed(seed=5)

all_formulae = unique_formulae.copy()

test_size = 0.30
train_size = 1 - test_size


num_test_samples = int(round(test_size * len(unique_formulae)))
num_train_samples = int(round(train_size * len(unique_formulae)))

test_formulae = np.random.choice(all_formulae, size=num_test_samples, replace=False)
all_formulae = [f for f in all_formulae if f not in test_formulae]

train_formulae = all_formulae.copy()

print('Number of training formulae:', len(train_formulae))
print('Number of testing formulae:', len(test_formulae))

df_train = df[df['formula'].isin(train_formulae)]
df_test = df[df['formula'].isin(test_formulae)]

print('')
print(f'train dataset shape: {df_train.shape}')
print(f'test dataset shape: {df_test.shape}\n')


train_formulae = set(df_train['formula'].unique())
test_formulae = set(df_test['formula'].unique())

common_formulae = train_formulae.intersection(test_formulae)
print(f'# of common formulae in intersection: {len(common_formulae)}; common formulae: {common_formulae}')


directory = r'--'
if not os.path.exists(directory):
    os.makedirs(directory)


df_train.to_csv(os.path.join(directory, 'train_data.csv'), index=False)
df_test.to_csv(os.path.join(directory, 'test_data.csv'), index=False)


print("finish")

