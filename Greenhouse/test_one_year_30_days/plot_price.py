import numpy as np
import matplotlib.pyplot as plt
from os import path as p
import pandas as pd


parent_path = "/home/pi/Documents/lighting/test_one_year/"

cum_price_h = []
cum_price_g = []
cum_price_p = []
df = []
m = ["Jan", "Feb", "Mar", "Apr", "May", "June", "July", "Aug", "Sep", "Oct", "Nov", "Dec"]
coeff = 0.25 / 2800

for m_num, month in enumerate(m):
    price_h = 0
    price_g = 0
    price_p = 0
    for day in range(1, 29):
        
        path = p.join(parent_path, f"{m_num+1:02}_{day}")
        path_h = p.join(path, f"f_min_heuristic_cost_{m_num+1}_{day}")
        path_g = p.join(path, f"f_min_global_cost_{m_num+1}_{day}")
        path_p = p.join(path, f"f_min_prediction_cost_{m_num+1}_{day}")

        price_h += np.loadtxt(path_h) * coeff
        price_g += np.loadtxt(path_g) * coeff
        price_p += np.loadtxt(path_p) * coeff
    
    cum_price_g.append(price_g)
    cum_price_h.append(price_h)
    cum_price_p.append(price_p)

    df.append([month, price_g, price_p, price_h, (price_p/28 - price_g/28), (price_h/28 - price_g/28)])
df = pd.DataFrame(df, columns=["month", "baseline", "prediction-based method", "heuristic method", "Prediction Cost Increase", "Heuristic Cost Increase"])
#df.plot(x="month", y=["baseline", "prediction-based method", "heuristic method"], kind="bar", rot=0)
df.plot(x="month", y=["Prediction Cost Increase", "Heuristic Cost Increase"], kind="line", rot=0, figsize=(20, 10))
plt.plot()
plt.gcf().savefig(p.join(parent_path, "diff_price"), dpi=400)