import numpy as np 
import matplotlib.pyplot as plt
from os import path as p


parent_path = "/home/pi/Documents/lighting/test_one_year/"
c_h_m = []
c_g_m = []
c_p_m = []
months = []
for month in range(1, 13):
    c_h = []
    c_g = []
    c_p = []
    days = []
    for day in range(1, 29):
        days.append(int(day))
        path = p.join(parent_path, f"{month:02}_{day}")
        c_h.append(np.loadtxt(p.join(path, f"f_min_heuristic_cost_{month}_{day}")))
        c_g.append(np.loadtxt(p.join(path, f"f_min_global_cost_{month}_{day}")))
        c_p.append(np.loadtxt(p.join(path, f"f_min_prediction_cost_{month}_{day}")))
    c_h = np.array(c_h)
    c_g = np.array(c_g)
    c_p = np.array(c_p)
    c_max = np.max((c_h, c_g, c_p))
    c_min = np.min((c_h, c_g, c_p))

    c_h_m.append(np.sum(c_h))
    c_g_m.append(np.sum(c_g))
    c_p_m.append(np.sum(c_p))
    months.append(month)

    plt.plot(days, c_p, label = 'Prediction', color='blue', marker='o')
    plt.plot(days, c_h, label = 'Heuristic', color='green', marker='*')
    plt.plot(days, c_g, label = 'Baseline', color='red', marker='o', linestyle='dashed')
    plt.xlim(0,29)
    plt.ylim(int(c_min)-1, int(c_max)+1)
    plt.xlabel(f'Day of month {month}')
    plt.ylabel("Cost Value")
    plt.title(f'Cost Comparison - {month}')
    plt.legend(loc="upper right",frameon=False,fontsize='medium')
    plt.grid()
    plt.gcf().set_size_inches(10.5,5)
    filename2 = f'cost_compare_{month}'
    plt.gcf().savefig(p.join(parent_path, filename2), dpi=400)
    plt.clf()

c_h_m = np.array(c_h_m)
c_g_m = np.array(c_g_m)
c_p_m = np.array(c_p_m)
c_max_m = np.max((c_h_m, c_g_m, c_p_m))
c_min_m = np.min((c_h_m, c_g_m, c_p_m))

plt.plot(months, c_p_m, label = 'Prediction', color='blue', marker='o')
plt.plot(months, c_h_m, label = 'Heuristic', color='green', marker='*')
plt.plot(months, c_g_m, label = 'Baseline', color='red', marker='o', linestyle='dashed')
plt.xlim(0,12)
plt.ylim(int(c_min_m)-1, int(c_max_m)+1)
plt.xlabel(f'Month')
plt.ylabel("Cost Value")
plt.title(f'Cost Comparison over 2012')
plt.legend(loc="upper right",frameon=False,fontsize='medium')
plt.grid()
plt.gcf().set_size_inches(10.5,5)
filename2 = f'cost_compare_over_year'
plt.gcf().savefig(p.join(parent_path, filename2), dpi=400)
plt.clf()