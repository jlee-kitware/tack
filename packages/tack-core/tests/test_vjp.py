# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""tack.lang.vjp: a kernel's adjoint against its forward derivative (tack.lang.jvp) by the dot
product, lambda . (J v) = (J^T lambda) . v, and its bookkeeping of written arrays."""

import numpy as np
import pytest

import tack
from tack.lang.jvp import jvp
from tack.lang.vjp import vjp


@pytest.fixture(autouse=True)
def _device(f64_backend):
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


@tack.func
def _sq(a):
    return a * a + 1.0


@tack.kernel
def _nested(x, y):
    # Device functions called inside expressions, one inside another's argument.
    for i in range(x.shape[0]):
        y[i] = 3.0 * _sq(x[i]) + tack.sqrt(_sq(_sq(x[i]) * 0.5))


@tack.kernel
def _stencil(x, q, y, acc):
    # Each cell reads its neighbours (the adjoint's reads become scatters) through a loop of known
    # trip count, and adds into an array it also reads (updated in place).
    n = q
    for i in range(1, x.shape[0] - 1):
        s = x[i] * 0.0
        for j in range(n):
            s += x[i - 1 + j] * x[i - 1 + j] * (j + 1.0)
        y[i] = tack.sqrt(s)
        acc[i] = acc[i] + s * x[i]


def _dot_test(kern, active, inputs, outputs, consts=None, n=200, seed=0):
    rng = np.random.default_rng(seed)
    arrays = {k: np.asarray(v, np.float64) for k, v in inputs.items()}
    fk, tangents = jvp(kern, active)
    bk, adjoints = vjp(kern, active, **(consts or {}))
    assert sorted(tangents) == sorted(adjoints)
    names = kern.func.__code__.co_varnames[:kern.func.__code__.co_argcount]
    v = {a: rng.normal(size=arrays[a].shape) for a in active}
    lam = {o: rng.normal(size=arrays[o].shape) for o in outputs}

    scal = {k: v_ for k, v_ in inputs.items() if not hasattr(v_, "shape")}
    arrays = {k: v_ for k, v_ in arrays.items() if v_.shape != ()}
    a = [tack.array(arrays[n_].copy()) if n_ in arrays else scal[n_] for n_ in names]
    t = {k: tack.array(v[k]) if k in v else tack.zeros(arrays[k].shape, tack.f64) for k in tangents}
    fk(*a, *[t[k] for k in tangents])
    jv = {o: np.asarray(t[o].numpy()) for o in outputs}
    a = [tack.array(arrays[n_].copy()) if n_ in arrays else scal[n_] for n_ in names]
    b = {k: tack.array(lam[k]) if k in lam else tack.zeros(arrays[k].shape, tack.f64) for k in adjoints}
    bk(*a, *[b[k] for k in adjoints])
    jtl = {k: np.asarray(b[k].numpy()) for k in adjoints}
    left = sum(float(lam[o] @ jv[o]) for o in outputs)
    right = sum(float(v[k] @ jtl[k]) for k in active)
    return left, right, jtl


def test_the_adjoint_of_a_kernel_is_its_forward_derivative_transposed():
    rng = np.random.default_rng(3)
    x, w = rng.uniform(-2.0, 2.0, 300), rng.uniform(0.1, 1.0, 300)
    left, right, jtl = _dot_test(_toy, ["x"], {"x": x, "w": w, "y": np.zeros(300), "z": np.zeros(300)},
                                 ["y", "z"])
    assert abs(left - right) < 1e-12 * abs(left), (left, right)
    assert np.abs(jtl["y"]).max() == 0.0 and np.abs(jtl["z"]).max() == 0.0   # consumed
    left, right, _ = _dot_test(_toy, ["x", "w"], {"x": x, "w": w, "y": np.zeros(300), "z": np.zeros(300)},
                               ["y", "z"], seed=1)
    assert abs(left - right) < 1e-12 * abs(left), (left, right)


def test_neighbour_reads_scatter_and_in_place_updates_keep_their_share():
    rng = np.random.default_rng(4)
    x = rng.uniform(0.5, 1.5, 100)
    acc = rng.normal(size=100)
    left, right, jtl = _dot_test(_stencil, ["x", "acc"], {"x": x, "q": 3, "y": np.zeros(100), "acc": acc},
                                 ["y", "acc"], consts={"q": 3})
    assert abs(left - right) < 1e-12 * abs(left), (left, right)


def test_calls_inside_expressions():
    x = np.random.default_rng(5).normal(size=50)
    left, right, _ = _dot_test(_nested, ["x"], {"x": x, "y": np.zeros(50)}, ["y"])
    assert abs(left - right) < 1e-12 * abs(left), (left, right)
