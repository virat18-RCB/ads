import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer(as_frame=True)
df = data.frame[['mean radius', 'mean area', 'target']].copy()
df = pd.concat([df, df.iloc[[0]]], ignore_index=True)  
df.loc[1, 'mean radius'] = np.nan                     
df.loc[2, 'mean area'] = 9999.0                        

print("Original rows:", len(df))

df = df.drop_duplicates()
print("After removing duplicates:", len(df))


df['mean radius'] = df['mean radius'].fillna(df['mean radius'].mean())
print("Missing values left:", df.isna().sum().sum())

z = np.abs((df['mean area'] - df['mean area'].mean()) / df['mean area'].std())
df = df[z < 3]
print("After removing outliers:", len(df))
