import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
ls = LabelEncoder()
df = pd.read_csv("Housing.csv")
categorical_columns = df.select_dtypes(include="object").columns

print(categorical_columns)
for col in categorical_columns:
    print(col, df[col].unique())

# label encoding (0/1)

df["mainroad"]= ls.fit_transform(df["mainroad"])
df["guestroom"]=ls.fit_transform(df["guestroom"])
df["basement"]=ls.fit_transform(df["basement"])
df["hotwaterheating"]=ls.fit_transform(df["hotwaterheating"])
df["airconditioning"]=ls.fit_transform(df["airconditioning"])
df["prefarea"]=ls.fit_transform(df["prefarea"])

# one hot encoder category
df_encoded = pd.get_dummies(
    df["furnishingstatus"],
    dtype=int
)

df = pd.concat([df, df_encoded], axis=1)

df.drop("furnishingstatus", axis=1, inplace=True)

print(df.shape)
print(df.columns.tolist())
df.to_csv("Housing_Preprocessed.csv", index=False)
