import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tasks import draw_frame

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
STEP = 10


iris = load_iris(); X, y = iris.data[:, 2:4], iris.target
train, val = train_test_split(np.arange(len(y)), test_size=.3,
                              stratify=y, random_state=42)
scaler = StandardScaler().fit(X[train])
xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
grid = scaler.transform(np.c_[xx.ravel(), yy.ravel()])
Xs = scaler.transform(X)
shape = xx.shape


d = np.load("data/learning_states.npz")
W = next(a for a in d.values() if a.ndim == 3)          # (301, 2, 3)
b = next(a for a in d.values() if a.ndim == 2)          # (301, 3)
h = np.genfromtxt("data/learning_history.csv", delimiter=",", names=True)
names = list(h.dtype.names)
tr_col = next((n for n in names if "train" in n.lower()), None)
va_col = next((n for n in names if "val" in n.lower()), None)
print("history cols:", names, "rows:", len(h))

def acc_at(e):
    return float(((scaler.transform(X[val]) @ W[e] + b[e]).argmax(1) == y[val]).mean())

e_last = len(W) - 1
print("state %d val accuracy: %.4f  (expect 0.9111)" % (e_last, acc_at(e_last)))
for e in (0, 15, 300):
    if e <= e_last:
        print("  epoch %3d  val %.1f%%" % (e, 100 * acc_at(e)))


frames = [e for e in range(0, len(W), STEP)]
if frames[-1] != e_last:
    frames.append(e_last)
fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")

def update(e):
    draw_frame(ax, {"W": W[e], "b": b[e], "epoch": e,
                    "train": h[tr_col][e], "val": h[va_col][e]},
               grid, shape, Xs, y)
    return []

FuncAnimation(fig, update, frames=frames, blit=False).save(
    OUT / "learning_replay.gif", writer=PillowWriter(fps=6), dpi=110)
plt.close(fig)
print("saved", OUT / "learning_replay.gif", len(frames), "frames")


ep = h["epoch"] if "epoch" in names else np.arange(len(h))
fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
ax.plot(ep, h[tr_col], label="Train")
ax.plot(ep, h[va_col], label="Validation")
for e in (0, 15, 300):
    ax.axvline(e, ls=":", c="0.6", lw=0.9)
    ax.annotate("epoch %d" % e, (e, 0.02), fontsize=8, color="0.35", rotation=90)
ax.set_xlabel("epoch"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.02)
ax.legend(loc="lower right"); ax.set_title("Accuracy across saved states")
fig.savefig(OUT / "learning_accuracy.png", dpi=160); plt.close(fig)


picks = [e for e in (0, 15, e_last) if e <= e_last]
fig, axes = plt.subplots(1, len(picks), figsize=(4.2 * len(picks), 3.8),
                         layout="constrained")
for ax, e in zip(np.ravel(axes), picks):
    draw_frame(ax, {"W": W[e], "b": b[e], "epoch": e,
                    "train": h[tr_col][e], "val": h[va_col][e]},
               grid, shape, Xs, y)
fig.suptitle("Predicted regions at three saved states", fontsize=11)
fig.savefig(OUT / "learning_snapshots.png", dpi=160); plt.close(fig)
print("done")