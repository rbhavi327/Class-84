import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
print(sns.get_dataset_names())
df = sns.load_dataset('penguins')

print('First 10 rows of penguins dataset')
print(df.head(10))

print('\n Shape of dataset:')
print(df.shape)

print('\n Last few rows:')
print(df.tail())

print('\nNumber of null values:')
print(df.isnull().sum())

print('\n bASIC INFO:')
print(df.info())

print('\n Datatypes:')
print(df.dtypes)

print('\n Details on dataset:')
print(df.describe())

corr = df.corr(numeric_only=True)
print('\n Correlation:')
print(corr)

sns.heatmap(data=corr,annot=True)
plt.show()

df.select_dtypes(include=[np.number]).hist(figsize=(12,8))
plt.show()

df.select_dtypes(include=[np.number]).plot(kind='box',subplots=True,layout=(3,2),sharex=False,sharey=False,figsize=(8,12))
plt.show()

print(df.sex.value_counts())
print(df.island.value_counts())
print(df.species.value_counts())

sns.countplot(data=df,x='sex')
plt.show()

sns.countplot(data=df,x='island')
plt.show()

sns.countplot(data=df,x='species')
plt.show()

sns.countplot(data=df,x='sex',hue='species')
plt.show()

sns.countplot(data=df,x='island',hue='species')
plt.show()

sns.countplot(data=df,x='island',hue='sex')
plt.show()

sns.pairplot(data=df,hue='species')
plt.show()