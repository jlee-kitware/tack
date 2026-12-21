# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``shape_weights``: the weights that turn how a signed distance changes at a surface's points into how an integral over the region it bounds changes -- the shape derivative (Hadamard's formula) on a mesh, for an optimisation's adjoint."""

import tack
from tack import arrays
from tack.dataset.algorithms._common import _converted, _field, _measure_unit, _with_basis
from tack.dataset.dataset import DataSet, Field
from tack.dataset.spaces import H1
from tack.runtime.dispatch import on_inputs_device

__all__ = ['shape_weights']


@tack.kernel
def _weights(areas, f, has_f, g, has_g, out):
    for i in range(out.shape[0]):
        w = -areas[i]
        if has_f == 1:
            w = w * f[i]
        if has_g == 1:
            if g[i] > 0.0:
                w = w / g[i]
            else:
                w = w * 0.0           # no normal: the surface does not move there
        out[i] = w


@tack.kernel
def _magnitudes(g, out):
    for i in range(out.shape[0]):
        out[i] = sqrt(g[i].dot(g[i]))


@on_inputs_device
def shape_weights(surface, integrand=None, gradient=None, name="shape_weights"):
    """``surface`` with ``name``, a weight a point for the shape derivative of
    J = integral of ``integrand`` (1 by default: the volume) over the region
    ``d < 0`` that the surface bounds, ``d`` a signed distance (negative inside, as
    ``tack.dataset.implicit``'s functions) whose zero level the surface is. Where
    a design changes ``d`` at the points by ``dd_i``, the region's boundary moves
    out by ``-dd_i / |grad d|_i`` and J changes, to first order, by the sum of
    ``w_i * dd_i``, with

        w_i = -f_i * A_i / |grad d|_i,

    Hadamard's formula, ``dJ = integral over the boundary of f V_n dA``, by the
    points' shares of the surface: ``A_i``, the integral of point i's shape
    function over the cells (the weights ``integrate`` sums point data by, so
    the sum of the ``A_i`` is the surface's area; cells below the mesh's
    dimension and cells not owned weigh nothing). The weights are dJ/dd at the
    points, what an adjoint hands a distance's own derivatives (a
    ``tack.expr.compile_vjp`` of ``d`` with respect to its parameters, at the
    surface's points, gives dJ/dp from them in one launch).

    ``integrand``: a scalar field on the points (values or ``H1``), f at the
    boundary; its name, a ``Field``, or a field expression. ``gradient``: the
    distance's gradient at the points, a vector field or its magnitude as a
    scalar one; by default ``|grad d| = 1``, as for a true signed distance. A
    point where it is zero gets weight 0. The weights are J's unit per length, the
    integrand's unit times the surface's area unit, where both are known.

    The surface is a closed mesh of the region's whole boundary, such as
    ``contour`` of ``d`` at 0 or an implicit body's mesh; J's derivative with
    respect to an integrand that itself depends on the design, and the area's
    own derivative (which needs the mean curvature), are not in it."""
    from tack.dataset import units
    from tack.dataset.algorithms.cell_geometry import cell_geometry
    from tack.dataset.algorithms.integrate import _top_cells, _Weights

    if not isinstance(surface, DataSet):
        raise TypeError("shape_weights takes a DataSet: the mesh of one region's boundary")
    if not isinstance(surface.geometry.space, H1):
        raise TypeError("shape_weights needs an H1 geometry: one position per point")
    n = surface.num_points
    dtype = surface.dtype

    def points(field, what):
        field = _with_basis(surface, _field(surface, field))
        if not isinstance(field.space, H1) or getattr(field.space, "order", 1) != 1:
            raise TypeError(f"shape_weights's {what} is a field on the points")
        return field

    measures = _top_cells(surface, arrays.materialize(cell_geometry(surface).measure.values))
    areas = _Weights(surface, measures).points()
    if areas is None:
        raise TypeError("shape_weights needs a mesh whose points have shape functions: an "
                        "unstructured or structured topology")
    f_unit, has_f, f = None, 0, areas
    if integrand is not None:
        field = points(integrand, "integrand")
        if arrays.width_of(field.values):
            raise TypeError("shape_weights's integrand is a scalar field")
        f_unit, has_f, f = field.unit, 1, _converted(field.values, dtype)
    has_g, g = 0, areas
    if gradient is not None:
        field = points(gradient, "gradient")
        width = arrays.width_of(field.values)
        g = _converted(field.values, dtype)
        if width:
            if width != 3:
                raise TypeError(f"shape_weights's gradient is a 3-vector, not a {width}-vector")
            mags = tack.empty((n,), dtype)
            if n:
                _magnitudes(g, mags)
            g = mags
        has_g = 1
    weights = tack.empty((n,), dtype)
    if n:
        _weights(areas, f, has_f, g, has_g, weights)
    area_unit = _measure_unit(surface)
    unit = None
    if area_unit is not None and (integrand is None or f_unit is not None):
        parts = [(area_unit, 1)]
        if integrand is not None:
            parts.insert(0, (f_unit, 1))
        unit = units.derived(*parts)
    out = DataSet(surface.topology, surface.geometry, fields=dict(surface.fields),
                  sets=dict(surface.sets), dtype=dtype, **surface._frame())
    out.fields[name] = Field(H1(out), weights, unit)
    from tack.dataset.ghosts import keep_marks

    return keep_marks(surface, out)
