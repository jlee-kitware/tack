### Added

- `shape_weights(surface, integrand=None, gradient=None)`: a weight a point of a
  region's boundary mesh, `-f A / |grad d|`, that turns how a signed distance changes
  at the points into how the integral of `f` (the volume, by default) over the region
  changes: Hadamard's shape derivative, by the points' shares of the surface that
  `integrate` weighs point data by. The weights are what an adjoint hands
  `tack.expr.compile_vjp` to get an integral's derivatives with respect to a shape's
  parameters.
