# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``shape_weights``: the shape derivative of integrals over a ball, from the contour of
its signed distance, held to the derivatives in closed form."""

import math

import numpy as np
import pytest

import tack
import tack.dataset as td

pytestmark = pytest.mark.quick

R = 1.0


@pytest.fixture(autouse=True)
def on_each_f64_backend(f64_backend):
    yield f64_backend
    tack.set_default_device("cpu")


def _sphere(dtype=tack.f64, n=41):
    """The zero contour of ``|x| - R`` on a grid of ``n`` points an axis, in metres,
    with its points' outward normals (the distance's gradient) on the host."""
    h = 3.0 / (n - 1)
    data = td.uniform_grid((n, n, n), origin=(-1.5,) * 3, spacing=(h,) * 3, unit="m",
                           dtype=dtype)
    x = data.positions()
    data.fields["d"] = td.Field(td.H1(data), tack.array(np.linalg.norm(x, axis=1) - R,
                                                        dtype=dtype), unit="m")
    surface = td.contour(data, "d", 0.0)
    p = surface.positions().astype(np.float64)
    return surface, p, p / np.linalg.norm(p, axis=1)[:, None]


def _weights(surface, **given):
    out = td.shape_weights(surface, **given)
    return out.fields["shape_weights"], out


@pytest.mark.parametrize("dtype", [tack.f32, tack.f64])
def test_the_volume_grows_by_the_area_as_the_radius_does(dtype):
    surface, _, _ = _sphere(dtype)
    w, out = _weights(surface)
    # d = |x| - R: dd/dR = -1 at every point, so dV/dR = -sum(w) = the sphere's area.
    assert -np.sum(w.values.numpy(), dtype=np.float64) == pytest.approx(4 * math.pi * R**2,
                                                                       rel=3e-3)
    assert w.unit == "m**2"
    assert set(surface.fields) < set(out.fields)


def test_moving_the_ball_leaves_its_volume_and_moves_an_integral_of_position():
    surface, p, normals = _sphere()
    w = _weights(surface)[0].values.numpy()
    # Moving the centre by c: dd/dc = -n at the points.
    assert np.abs((w[:, None] * -normals).sum(axis=0)).max() < 1e-10
    surface.fields["x"] = td.Field(td.H1(surface), tack.array(p[:, 0]), unit="m")
    wx, _ = _weights(surface, integrand="x")
    # d/dc_x of the integral of x over the ball is its volume.
    assert (wx.values.numpy() * -normals[:, 0]).sum() == pytest.approx(4 * math.pi * R**3 / 3,
                                                                       rel=3e-3)
    assert wx.unit == "m**3"


def test_an_integrand_weighs_the_points():
    surface, p, _ = _sphere()
    surface.fields["z2"] = td.Field(td.H1(surface), tack.array(p[:, 2] ** 2), unit="m^2")
    w, _ = _weights(surface, integrand="z2")
    # d/dR of the integral of z^2 over the ball: 4 pi R^4 / 3.
    assert -w.values.numpy().sum() == pytest.approx(4 * math.pi * R**4 / 3, rel=3e-3)
    assert w.unit == "m**4"


def test_the_gradient_divides_as_a_vector_or_its_magnitude():
    surface, _, normals = _sphere(n=21)
    plain = _weights(surface)[0].values.numpy()
    surface.fields["g"] = td.Field(td.H1(surface), tack.array(2 * normals, dtype=tack.vec3()))
    surface.fields["m"] = td.Field(td.H1(surface), tack.array(np.full(len(normals), 2.0)))
    surface.fields["zero"] = td.Field(td.H1(surface), tack.zeros((surface.num_points,), tack.f64))
    assert np.allclose(_weights(surface, gradient="g")[0].values.numpy(), plain / 2)
    assert np.allclose(_weights(surface, gradient="m")[0].values.numpy(), plain / 2)
    assert not _weights(surface, gradient="zero")[0].values.numpy().any()


def test_the_points_shares_are_integrates_weights():
    surface, _, _ = _sphere(n=21)
    w = _weights(surface)[0].values.numpy()
    assert -w.sum() == pytest.approx(td.integrate(surface).measure, rel=1e-12)


def test_what_is_not_a_point_field_or_a_surface_is_refused():
    surface, _, _ = _sphere(n=11)
    surface.fields["c"] = td.Field(td.Constant(surface), tack.zeros((surface.num_cells,),
                                                                    tack.f64))
    surface.fields["v"] = td.Field(td.H1(surface), tack.zeros((surface.num_points,),
                                                              tack.vec3()))
    with pytest.raises(TypeError, match="on the points"):
        td.shape_weights(surface, integrand="c")
    with pytest.raises(TypeError, match="scalar"):
        td.shape_weights(surface, integrand="v")
    with pytest.raises(TypeError, match="DataSet"):
        td.shape_weights(td.PartitionedDataSet([surface]))
