import pandas as pd
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("deep_learning/cleaned_therapy_fee_data.csv")
x = df.drop(["PATIENT_ID", "AMOUNT"], axis=1)
y = df[["AMOUNT"]]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=45)

x_scaler = StandardScaler()
y_scaler = StandardScaler()
x_train_s = x_scaler.fit_transform(x_train)
x_test_s = x_scaler.transform(x_test)
y_train_s = y_scaler.fit_transform(y_train)

model = keras.Sequential([
    keras.Input(shape=(8,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(1),
])

model.compile(optimizer="adam", loss="mse")
history = model.fit(x_train_s, y_train_s, epochs=100, batch_size=32, verbose=0)

pred = y_scaler.inverse_transform(model.predict(x_test_s))

print("MAE:", mean_absolute_error(y_test, pred))
print("R2:", r2_score(y_test, pred))

import matplotlib.pyplot as plt

plt.plot(history.history["loss"])
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss curve")
plt.savefig("deep_learning/loss_curve.png")

import joblib
model.save("deep_learning/model.keras")
joblib.dump(x_scaler, "deep_learning/x_scaler.pkl")
joblib.dump(y_scaler, "deep_learning/y_scaler.pkl")