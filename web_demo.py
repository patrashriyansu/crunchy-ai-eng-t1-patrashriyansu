import numpy as np
from web_common import ROOT, serve

m = np.load(ROOT / "demo_model.npz")
names = ["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup","Latitude","Longitude"]
fields = [{"name":n,"label":n,"type":"number","value":round(float(v),3)}
          for n,v in zip(names,m["x_mean"])]

def predict(data):
    x = np.array([float(data[n]) for n in names])
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1e8:
        raise ValueError("Enter finite values within the supported range")
    x = (x-m["x_mean"])/m["x_scale"]
    for i in range(3):
        x = x @ m[f"w{i}"] + m[f"b{i}"]
        if i < 2: x = np.maximum(x,0)
    value = float((x*m["y_scale"]+m["y_mean"]).item())*100000
    return {"estimated_median_house_value_usd":round(value,2),
            "note":"Model estimate for a census block group. Extreme inputs may be unreliable."}

if __name__ == "__main__":
    serve("California housing neural network",
          "NumPy network trained with manual backpropagation. Inputs follow the California housing dataset units.",
          fields,predict,{"Training curve":"results/learning_curve.png","Measured results":"results/metrics.json"})
