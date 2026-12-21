# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""tack.lang.jvp: a kernel's forward-mode derivative against central differences."""

import numpy as np
import pytest

import tack
from tack.lang.jvp import jvp


@pytest.fixture(autouse=True)
def _device(f64_backend):
    """Every device with f64 (the comparisons are to 1e-8)."""
    yield


@tack.func
def _pair(a, b):
    return a * a + b, a * b


@tack.func
def _soft(x, w):
    p, r = _pair(x, 1.0)
    return tack.sqrt(p + w * w), r


@tack.kernel
def _toy(x, w, y, z):
    for i in range(x.shape[0]):
        t, r = _soft(x[i], w[i])
        if x[i] > 0.0:
            t = t * 2.0
        y[i] = max(t, 1.5) * tack.exp(x[i] / 3.0) - tack.log(1.0 + r * r)
        z[i] = min(abs(x[i]), w[i]) / t + (x[i] if w[i] > 0.5 else -x[i]) ** 2


def _run(x, w):
    y, z = tack.zeros((len(x),), tack.f64), tack.zeros((len(x),), tack.f64)
    _toy(tack.array(x), tack.array(w), y, z)
    return y.numpy(), z.numpy()


def test_a_kernels_tangent_is_its_central_difference():
    rng = np.random.default_rng(3)
    x, w, v = rng.uniform(-2.0, 2.0, 200), rng.uniform(0.1, 1.0, 200), rng.normal(size=200)
    k, tangents = jvp(_toy, ["x"])
    assert tangents == ["x", "y", "z"]
    y, z, yd, zd = (tack.zeros((200,), tack.f64) for _ in range(4))
    k(tack.array(x), tack.array(w), y, z, tack.array(v), yd, zd)
    y0, z0 = _run(x, w)
    np.testing.assert_array_equal(y.numpy(), y0)  # the values are the kernel's own
    np.testing.assert_array_equal(z.numpy(), z0)
    h = 1e-6
    (yp, zp), (ym, zm) = _run(x + h * v, w), _run(x - h * v, w)
    np.testing.assert_allclose(yd.numpy(), (yp - ym) / (2 * h), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(zd.numpy(), (zp - zm) / (2 * h), rtol=1e-6, atol=1e-8)


def test_an_inactive_array_has_no_tangent():
    k, tangents = jvp(_toy, ["w"])
    assert tangents == ["w", "y", "z"]
    with pytest.raises(ValueError):
        jvp(_toy, ["q"])
