"""3순위 1D-CNN의 손으로 쓴 미분이 수치 미분과 같은지 검사."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import p3_experiments as p3  # noqa: E402


@pytest.mark.parametrize("heads", [1, 2])
def test_cnn_gradients_match_numeric(heads: int) -> None:
    rng = np.random.default_rng(0)
    x, s = rng.normal(size=(5, 4, 14)), rng.normal(size=(5, 3))
    y, c = rng.normal(size=5), (rng.random(5) > 0.5).astype(float)
    net = p3.CurveNet(4, 14, 3, heads, seed=1)

    def loss() -> float:
        out = net.forward(x, s)[0]
        total = np.mean((out[:, 0] - y) ** 2)
        if heads == 2:
            p = 1 / (1 + np.exp(-out[:, 1]))
            total += 0.5 * np.mean(-(c * np.log(p) + (1 - c) * np.log(1 - p)))
        return total

    out, cache = net.forward(x, s)
    e = p3.output_error(out, y, c if heads == 2 else None, 0.5)
    analytic = net.grads(x, s, e, cache)
    for param, grad in zip(net.p, analytic, strict=True):
        flat = param.reshape(-1)
        for i in range(0, flat.size, max(1, flat.size // 7)):
            old = flat[i]
            flat[i] = old + 1e-6
            up = loss()
            flat[i] = old - 1e-6
            down = loss()
            flat[i] = old
            assert grad.reshape(-1)[i] == pytest.approx((up - down) / 2e-6, rel=1e-4, abs=1e-8)


def test_im2col_windows() -> None:
    x = np.arange(2 * 1 * 5, dtype=float).reshape(2, 1, 5)
    p = p3.im2col(x, 3)
    assert p.shape == (2, 3, 3)
    assert p[0, 1].tolist() == [1, 2, 3]
