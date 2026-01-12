import numpy as np
from data import load_data, prepare
from model import build
from sklearn.metrics import mean_squared_error
import math

df = load_data()
X_train, y_train, X_test, y_test, scaler = prepare(df)

X_train, X_test = map(lambda x: np.array(x), (X_train, X_test))
y_train, y_test = map(lambda x: np.array(x), (y_train, y_test))

model = build((X_train.shape[1], X_train.shape[2]))
model.fit(X_train, y_train, epochs=20, batch_size=32)

pred = model.predict(X_test)
rmse = math.sqrt(mean_squared_error(y_test, pred))
print("RMSE:", rmse)

model.save("lstm_model.h5")
