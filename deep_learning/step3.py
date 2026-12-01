import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("deep_learning/cleaned_therapy_fee_data.csv")

x = df.drop(["PATIENT_ID", "AMOUNT"], axis=1)
y = df["AMOUNT"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=45)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

print(x_train.iloc[0].values)
print(x_train_scaled[0])