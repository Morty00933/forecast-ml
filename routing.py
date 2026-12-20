"""A separate synthetic diagnostic. No production data or changes to the demo."""

import numpy as np

from forecast_ml import predict


def sample():
    rng = np.random.default_rng(20261220)
    n = 12
    regular = rng.poisson(25, size=(n, 156))
    sparse = np.zeros_like(regular)
    sparse[:, 2::5] = rng.poisson(30, size=sparse[:, 2::5].shape)
    new = np.zeros_like(regular)
    new[:, 100:] = rng.poisson(12, size=(n, 56))
    declining = regular.copy()
    declining[:, 100:] = rng.poisson(5, size=(n, 56))
    return np.vstack((regular, sparse, new, declining, np.zeros_like(regular)))


def scores(fact, model):
    diff = model - fact
    mae = abs(diff).mean()
    total = fact.sum()
    if not total:
        return f"MAE {mae:.2f} | BIAS n/a | excess {model.sum():.1f}"
    return f"MAE {mae:.2f} | BIAS {100 * diff.sum() / total:+.2f}%"


def trial():
    panel = sample()
    info = {}
    models, _, _ = predict(panel[:, :104], ["group"] * len(panel), diagnostics=info)
    base = models["Ансамбль · LightGBM и прошлый год"]
    route = models["Маршрутизация по активности"]
    branches = np.asarray(info["routes"])
    yield "Branch | SKU | Different | Blend | Router"
    for label in ["ensemble", "intermittent", "new", "declining", "zero", "all"]:
        ix = branches == label if label != "all" else np.ones(len(panel), dtype=bool)
        fact = panel[ix, 104:]
        changed = np.any(route[ix] != base[ix], axis=1).sum()
        yield f"{label} | {ix.sum()} | {changed} | {scores(fact, base[ix])} | {scores(fact, route[ix])}"


if __name__ == "__main__":
    print("\n".join(trial()))
