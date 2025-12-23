from flask import Flask, render_template, request
import pickle
import shap
import numpy as np

app = Flask(__name__)

with open("parkinson_model.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    color = "black"
    advice = ""
    risk = ""
    confidence = 0
    shap_features = []

    if request.method == "POST":
        try:

            Fo = float(request.form.get("fo", 0))
            Fhi = float(request.form.get("fhi", 0))
            Flo = float(request.form.get("flo", 0))
            Jitter = float(request.form.get("jitter", 0))
            Shimmer = float(request.form.get("shimmer", 0))

            
            features = np.array([[Fo, Fhi, Flo, Jitter, Shimmer]])

            pred_prob = model.predict_proba(features)[0][1] * 100 
            confidence = round(pred_prob, 2)
            pred = model.predict(features)[0]

            
            if confidence >= 75:
                risk = "High Risk"
            elif confidence >= 50:
                risk = "Moderate Risk"
            else:
                risk = "Low Risk"

            
            result = "Parkinson Positive" if pred == 1 else "Parkinson Negative"
            color = "red" if pred == 1 else "green"

    
            advice = "Consult a doctor immediately." if pred == 1 else "No serious signs detected."

            
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(features)

    
            if isinstance(shap_values, list):
                shap_arr = np.array(shap_values[1]).flatten()  
            else:
                shap_arr = np.array(shap_values).flatten()

            feature_names = ["Fo", "Fhi", "Flo", "Jitter", "Shimmer"]


            top_idx = np.argsort(np.abs(shap_arr))[-2:][::-1]
            shap_features = []
            for i in top_idx:
                i = int(i)
                if i < len(feature_names):
                    shap_features.append((feature_names[i], round(float(shap_arr[i]), 3)))

        except ValueError:
            result = "Invalid input. Please enter numeric values."
            color = "orange"
            advice = ""
            confidence = 0
            risk = ""
            shap_features = []

    return render_template(
        "index.html",
        result=result,
        color=color,
        advice=advice,
        risk=risk,
        confidence=confidence,
        shap_features=shap_features
    )


if __name__ == "__main__":
    app.run(debug=True)
