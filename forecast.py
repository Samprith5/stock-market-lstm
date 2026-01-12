import numpy as np
from tensorflow.keras.models import load_model

def forecast(model, last_seq, days=7):
    preds = []
    seq = last_seq.copy()

    for _ in range(days):
        p = model.predict(seq.reshape(1,*seq.shape))[0,0]
        preds.append(p)
        seq = np.roll(seq, -1, axis=0)
        seq[-1,0] = p

    return preds
