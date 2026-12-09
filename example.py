import numpy as np

from forecast_ml import predict

history = np.random.default_rng(1).poisson(30, (12, 104))
models, weight, totals = predict(history, ["a", "b"] * 6)
print("Вес LightGBM", weight)
for name, value in models.items():
    print(name, value.shape, round(value.sum(), 1))
