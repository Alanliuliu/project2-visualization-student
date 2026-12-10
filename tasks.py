"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
_CMAP3 = ListedColormap(["#8dd3c7", "#fdb462", "#8c96c6"])   # setosa / versicolor / virginica
_NORM3 = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], _CMAP3.N)

def _coefs(model):
    est = model
    if hasattr(model, "named_steps"):
        est = list(model.named_steps.values())[-1]
    return np.ravel(est.coef_), float(np.ravel(est.intercept_)[0])


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    region = np.asarray(region)
    if region.shape != xx.shape:
        region = region.reshape(xx.shape)
    if region.dtype.kind in "USO":
        names = list(dict.fromkeys(region.ravel()))
        lut = {n: i for i, n in enumerate(names)}
        region = np.vectorize(lut.__getitem__)(region)

    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=_CMAP3, norm=_NORM3, alpha=0.35)
    ax.contour(xx, yy, region, levels=[0.5, 1.5],
               colors="0.25", linewidths=0.9)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=_CMAP3, norm=_NORM3,
               edgecolor="k", linewidths=0.5, s=34, zorder=3)
    ax.set_xlabel("Petal length $x_3$ (cm)")
    ax.set_ylabel("Petal width $x_4$ (cm)")
    ax.set_aspect("equal")
    return ax


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    probs = np.asarray(probabilities)
    if probs.shape[-1] != len(class_names):
        probs = np.moveaxis(probs, 0, -1)

    levels = np.linspace(0.0, 1.0, 11)
    for k, (ax, name) in enumerate(zip(np.ravel(axes), class_names)):
        P = probs[..., k]
        im = ax.contourf(xx, yy, P, levels=levels, cmap="viridis")
        ax.contour(xx, yy, P, levels=[0.5], colors="w", linewidths=1.2)
        ax.set_title("P(%s)" % name)
        ax.set_xlabel("Petal length $x_3$ (cm)")
        ax.set_ylabel("Petal width $x_4$ (cm)")
        ax.set_aspect("equal")
        cb = ax.figure.colorbar(im, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1])
        cb.set_label("P(%s)" % name)
    return axes


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    w, b = _coefs(model)

    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap=_CMAP3, norm=_NORM3,
               edgecolor="k", linewidths=0.4, s=26, depthshade=False)

    pad = 0.05
    x2 = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 40)
    x3 = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 40)
    X2, X3 = np.meshgrid(x2, x3)
    with np.errstate(divide="ignore", invalid="ignore"):
        X4 = -(w[0] * X2 + w[1] * X3 + b) / w[2]

    lo, hi = X[:, 2].min(), X[:, 2].max()
    X4 = np.where((X4 >= lo) & (X4 <= hi), X4, np.nan)
    ax.plot_surface(X2, X3, X4, color="0.55", alpha=0.30,
                    linewidth=0, antialiased=True)

    ax.set_xlabel("Sepal width $x_2$ (cm)")
    ax.set_ylabel("Petal length $x_3$ (cm)")
    ax.set_zlabel("Petal width $x_4$ (cm)")
    ax.set_zlim(lo, hi)
    ax.view_init(elev=20, azim=-60)
    return ax


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y, n=(11, 15, 11), positive=2):
    k = list(model.classes_).index(positive)
    rng = [np.linspace(X[:, i].min(), X[:, i].max(), n[i]) for i in range(3)]
    P3 = np.stack(np.meshgrid(*rng, indexing="ij"), axis=-1)
    probes = P3.reshape(-1, 3)
    q = model.predict_proba(probes)[:, k]

    ax.scatter(*probes.T, c=q, cmap="viridis", vmin=0, vmax=1,
               s=16, alpha=0.9, depthshade=False)
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], facecolors="none", edgecolors="k",
               s=28, linewidths=0.6)

    sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="viridis")
    sm.set_array([])
    cb = ax.figure.colorbar(sm, ax=ax, shrink=0.6, pad=0.08)
    cb.set_label("P(virginica)")

    ax.set_xlabel("Sepal width $x_2$ (cm)")
    ax.set_ylabel("Petal length $x_3$ (cm)")
    ax.set_zlabel("Petal width $x_4$ (cm)")
    ax.view_init(elev=20, azim=-60)
    return ax


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    if isinstance(state, dict):
        W, b = state["W"], state["b"]
        epoch, tr, va = state.get("epoch"), state.get("train"), state.get("val")
    else:
        W, b = state
        epoch = tr = va = None

    grid = np.asarray(grid, float)
    pred = (grid @ np.asarray(W) + np.asarray(b)).argmax(axis=1).reshape(shape)

    xs, ys = np.unique(grid[:, 0]), np.unique(grid[:, 1])
    xx, yy = np.meshgrid(xs, ys)

    ax.clear()
    ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=_CMAP3, norm=_NORM3, alpha=0.35)
    ax.contour(xx, yy, pred, levels=[0.5, 1.5], colors="0.25", linewidths=0.9)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=_CMAP3, norm=_NORM3,
               edgecolor="k", linewidths=0.5, s=30, zorder=3)
    ax.set_xlabel("Petal length $x_3$ (standardized)")
    ax.set_ylabel("Petal width $x_4$ (standardized)")
    ax.set_aspect("equal")
    if epoch is not None:
        ax.set_title("epoch %d   train %.1f%%   val %.1f%%"
                     % (epoch, 100 * tr, 100 * va))
    return ax