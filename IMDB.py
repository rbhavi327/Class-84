import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

df = pd.read_csv('IMDB_Dataset.csv')
print('First 3 rows of dataset')
print(df.head(3))

print('\n Last few rows:')
print(df.tail(3))

print('\nNumber of null values:')
print(df.isnull().sum())

print('\nINFO:')
print(df.info())

df.select_dtypes(include=[np.number]).hist(figsize=(12,8))
plt.show()

df.select_dtypes(include=[np.number]).plot(kind='box',subplots=True,layout=(3,2),sharex=False,sharey=False,figsize=(8,12))
plt.show()

sns.pairplot(data=df)
plt.show()
