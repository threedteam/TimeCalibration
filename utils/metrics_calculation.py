# tools/metrics_calculation.py
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def calculate_metrics(y_true, y_pred):
    return (
        mean_absolute_error(y_true, y_pred),
        mean_squared_error(y_true, y_pred),
        r2_score(y_true, y_pred)
    )

def load_data_points(file_path):
    data = np.loadtxt(file_path, skiprows=1, delimiter='\t')
    return data[:, 0], data[:, 1]