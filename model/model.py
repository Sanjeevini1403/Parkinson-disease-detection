import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


data = pd.read_csv("dataset/voice_data.csv")
X = data[["Fo", "Fhi", "Flo", "Jitter", "Shimmer"]]
y = data["Label"]  


model = RandomForestClassifier()
model.fit(X, y)

with open("parkinson_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained & saved as model.pkl")
