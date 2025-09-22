import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

# Load dataset
df = pd.read_csv('titanic.csv')

# Basic info
print(df.info())
print(df.isnull().sum())

# Handle missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)

# Encode categorical variables
df['Sex'] = LabelEncoder().fit_transform(df['Sex'])
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# Standardization
scaler = StandardScaler()
df[['Age','Fare']] = scaler.fit_transform(df[['Age','Fare']])

# Normalization (alternative)
minmax = MinMaxScaler()
df[['Age','Fare']] = minmax.fit_transform(df[['Age','Fare']])

# Outlier detection plot
plt.figure(figsize=(10,5))
sns.boxplot(data=df[['Age','Fare']])
plt.title('Boxplots for Outlier Detection')
plt.show()

# Save cleaned dataset
df.to_csv('titanic_cleaned.csv', index=False)
print("✅ Cleaned dataset saved as titanic_cleaned.csv")
