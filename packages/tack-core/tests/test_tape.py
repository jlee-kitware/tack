# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""tack.lang.tape: a program of launches run backward with the generated adjoints, against central
differences of the whole program."""

import numpy as np
import pytest

import tack
from tack.lang.tape import Tape


@pytest.fixture(autouse=True)
def _device(f64_backend):
    yield


@tack.kernel
def _square(x, y):
    for i in range(x.shape[0]):
        y[i] = x[i] * x[i]


@tack.kernel
def _shift(x, y):
    # In place on x, from y's neighbours.
    for i in range(1, x.shape[0] - 1):
        x[i] = x[i] + 0.5 * y[i + 1] * y[i - 1]


@tack.kernel
def _out(x, y, z):
    for i in range(x.shape[0]):
        z[i] = tack.sqrt(x[i] * x[i] + 1.0) * y[i]


def _program(x, y, z):
    _square(x, y)
    _shift(x, y)
    _square(x, y)          # y overwritten after _shift read it
    _shift(x, y)
    _out(x, y, z)


def _run(x0, y0):
    x, y, z = tack.array(x0.copy()), tack.array(y0.copy()), tack.zeros((len(x0),), tack.f64)
    _program(x, y, z)
    return [np.asarray(a.numpy()) for a in (x, y, z)]


def test_a_tape_runs_a_program_backward():
    rng = np.random.default_rng(7)
    n = 40
    x0, y0 = rng.uniform(-0.5, 0.5, n), rng.normal(size=n)
    lam = [rng.normal(size=n) for _ in range(3)]
    x, y, z = tack.array(x0.copy()), tack.array(y0.copy()), tack.zeros((n,), tack.f64)
    tape = Tape()
    with tape:
        _program(x, y, z)
    assert len(tape.launches) == 5
    tack.copyto(x, rng.normal(size=n))        # the tape keeps what each launch saw
    tack.copyto(y, rng.normal(size=n))
    tape.backward({x: lam[0], y: lam[1], z: lam[2]})
    gx, gy = np.asarray(tape.adjoint(x).numpy()), np.asarray(tape.adjoint(y).numpy())
    v = rng.normal(size=n)
    h = 1e-6

    def loss(xx, yy):
        return sum(float(l @ o) for l, o in zip(lam, _run(xx, yy)))
    fd_x = (loss(x0 + h * v, y0) - loss(x0 - h * v, y0)) / (2 * h)
    fd_y = (loss(x0, y0 + h * v) - loss(x0, y0 - h * v)) / (2 * h)
    assert abs(gx @ v - fd_x) < 1e-7 * abs(fd_x), (gx @ v, fd_x)
    assert abs(gy @ v - fd_y) < 1e-7 * max(abs(fd_y), 1.0), (gy @ v, fd_y)
    # y's first value is overwritten before anything reads it: no sensitivity
    assert np.abs(gy).max() == 0.0


@tack.kernel
def _count_down(n, out):
    # a while loop, integers only: recorded, never differentiated
    for i in range(out.shape[0]):
        k = n
        c = 0
        while k > 0:
            k = k // 2
            c = c + 1
        out[i] = c


def test_integer_kernel_with_while_on_tape():
    x = tack.array(np.array([1.0, 2.0, 3.0]))
    y = tack.zeros((3,), tack.f64)
    counts = tack.zeros((3,), tack.i32)
    with Tape() as tape:
        _count_down(5, counts)
        _square(x, y)
    tape.backward({y: np.ones(3)})
    assert np.asarray(counts.numpy()).tolist() == [3, 3, 3]
    assert np.allclose(np.asarray(tape.adjoint(x).numpy()), [2.0, 4.0, 6.0])
