"""Запуск одной дополнительной модели на синтетической истории."""

import argparse

import numpy as np
from forecast_ml.extended import extended

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("method", choices=["NHITS", "AutoGluon", "Chronos"])
    cli.add_argument("--steps", type=int, default=100)
    args = cli.parse_args()
    x = np.random.default_rng(42).poisson(25, (8, 208))
    forecast = extended(x[:, :156], args.method, steps=args.steps)
    print(args.method, forecast.shape, "MAE", np.abs(forecast - x[:, 156:]).mean())
