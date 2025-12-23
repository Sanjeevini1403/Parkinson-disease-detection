import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

data = pd.read_csv("parkinson.csv")

X = data[
    ["MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)", "MDVP:Jitter(%)", "MDVP:Shimmer"]
]

y = data["Status"]   

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

with open("parkinson_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model retrained correctly")
