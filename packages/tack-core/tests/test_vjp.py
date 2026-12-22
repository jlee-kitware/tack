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
def _accumulate(x, acc, y):
    # Elements a thread writes and reads back: an accumulation in place, and an element written
    # on both sides of a branch, read after it; reads of other elements after a write.
    for i in range(x.shape[0]):
        for j in range(3):
            acc[2 * i] = acc[2 * i] + x[i] * (j + 1.0) * acc[2 * i + 1]
        if x[i] > 0.0:
            acc[2 * i + 1] = acc[2 * i] * x[i]
        else:
            acc[2 * i + 1] = acc[2 * i] + 0.5
        y[i] = acc[2 * i + 1] * acc[2 * i] + tack.f64(tack.i32(tack.floor(x[i] * 3.0))) * x[i]


@tack.kernel
def _csr(rows, ptr, cols, vals, f, out):
    # A sparse matrix's rows (a loop whose trip count is known only when it runs: a sum).
    for k in range(rows.shape[0]):
        acc = f[0] * 0.0
        for j in range(ptr[k], ptr[k + 1]):
            w = vals[j] * vals[j]
            acc = acc + w * f[cols[j]] * f[cols[j]]
        out[rows[k]] = tack.sqrt(acc + 1.0)


_W = tack.constant((1, -1, 2))


@tack.func
def _mom(f, base, q):
    rho = f[base] * 0.0
    mx = rho
    for o in range(q):
        v = f[base + o]
        rho = rho + v
        mx = mx + v * _W[o]
    return rho, mx / rho


@tack.kernel
def _sums(f, out):
    # Loops of known trip count that sum (kept as loops): in a device function called twice, one
    # call in a branch; an integer counted along; and after writes to the array summed (unrolled).
    q = 3
    for i in range(out.shape[0]):
        a, b = _mom(f, i * q, q)
        c = a * 0.0
        if a > 1.0:
            c, d = _mom(f, ((i + 1) % out.shape[0]) * q, q)
        acc = a * 0.0
        m = 0
        for o in range(q):
            m = m + 1
            acc = acc + f[i * q + o] * m
        out[i] = a * b + c + acc * acc


@tack.kernel
def _write_then_sum(f, out):
    # A sum over elements the thread wrote: unrolled, each read finds the value written.
    q = 3
    for i in range(out.shape[0]):
        for o in range(q):
            f[i * q + o] = f[i * q + o] * 2.0 + 1.0
        a = f[i * q] * 0.0
        for o in range(q):
            a = a + f[i * q + o] * f[i * q + o]
        out[i] = a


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


def test_elements_read_back_after_a_write():
    rng = np.random.default_rng(6)
    x = rng.normal(size=80)
    acc = rng.normal(size=160)
    left, right, _ = _dot_test(_accumulate, ["x", "acc"], {"x": x, "acc": acc, "y": np.zeros(80)}, ["acc", "y"])
    assert abs(left - right) < 1e-12 * abs(left), (left, right)


def test_a_loop_of_unknown_trip_count_that_sums():
    rng = np.random.default_rng(8)
    n, m = 60, 30
    ptr = np.concatenate([[0], np.cumsum(rng.integers(0, 6, m))])
    cols = rng.integers(0, n, ptr[-1])
    inputs = {"rows": rng.permutation(n)[:m].astype(np.int64), "ptr": ptr.astype(np.int64),
              "cols": cols.astype(np.int64), "vals": rng.normal(size=ptr[-1]), "f": rng.normal(size=n),
              "out": np.zeros(n)}
    left, right, _ = _dot_test(_csr, ["vals", "f"], inputs, ["out"])
    assert abs(left - right) < 1e-12 * abs(left), (left, right)


@pytest.mark.parametrize("kern, outs", [(_sums, ["out"]), (_write_then_sum, ["f", "out"])])
def test_loops_of_known_trip_count_that_sum(kern, outs):
    f = np.random.default_rng(9).uniform(0.5, 1.5, 60)
    left, right, _ = _dot_test(kern, ["f"], {"f": f, "out": np.zeros(20)}, outs)
    assert abs(left - right) < 1e-12 * abs(left), (left, right)


@tack.kernel
def _fill_only(x, y):
    for i in range(y.shape[0]):
        y[i] = 2.5


def test_a_kernel_that_only_writes_clears_what_it_wrote():
    bk, adjoints = vjp(_fill_only, ["y"])
    assert adjoints == ["y"]
    yb = tack.array(np.ones(8))
    bk(tack.zeros((8,), tack.f64), tack.zeros((8,), tack.f64), yb)
    assert np.abs(yb.numpy()).max() == 0.0
