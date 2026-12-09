"""Tests of the plotting helpers (need only numpy + matplotlib)."""
import os
import tempfile

import numpy as np

import plotting


def _fake(num_classes=10, per_class=50, seed=0):
    rng = np.random.RandomState(seed)
    angles = 2 * np.pi * np.arange(num_classes) / num_classes
    centers = np.stack([np.cos(angles), np.sin(angles)], 1) * 10
    labels = np.repeat(np.arange(num_classes), per_class)
    feats = centers[labels] + rng.randn(len(labels), 2)
    return feats.astype(np.float32), labels, centers.astype(np.float32)


def test_shared_limit_covers_all_arrays():
    a = np.array([[1.0, -2.0]])
    b = np.array([[5.0, 3.0]])
    lim = plotting.shared_limit([a, b], margin=1.0)
    assert lim == 5.0


def test_npz_roundtrip():
    f, l, c = _fake()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "features", "test_ep5.npz")
        plotting.save_npz(path, f, l, c, lam=0.01, epoch=5, acc=97.5)
        r = plotting.load_npz(path)
    assert np.allclose(r["features"], f) and (r["labels"] == l).all()
    assert np.allclose(r["centers"], c)
    assert r["lam"] == 0.01 and r["epoch"] == 5 and r["acc"] == 97.5


def test_plots_are_written():
    f, l, c = _fake()
    with tempfile.TemporaryDirectory() as d:
        p1 = os.path.join(d, "viz", "one.png")
        plotting.save_plot(p1, f, l, c, title="t")
        entries = [{"title": "(%s)" % i, "features": f * (i + 1), "labels": l,
                    "centers": c * (i + 1)} for i in range(4)]
        p2 = os.path.join(d, "cmp.png")
        plotting.comparison_figure(entries, p2)
        assert os.path.getsize(p1) > 1000 and os.path.getsize(p2) > 1000


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
