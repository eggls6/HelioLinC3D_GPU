# Light time and self-consistent r(t)

Both options are on by default. Each can be switched off for comparison.

| Option | CLI | Default | Effect |
| --- | --- | --- | --- |
| `light_time=True` | `--no-light-time` to disable | on | Use the emission time \(t' = t - \rho/c\) for every detection. |
| `sc_iter=2` | `--sc-iter N` | 2 | Iterations of each arrow's angular momentum in \(r(t)\). `0` keeps the circular \(h\). |

## Light time

At \(\rho = 1\) au the light time is 8.3 minutes. A main-belt object moves about 7,000 km in that time, which
is about 10″ at 1 au. That is far above LSST's astrometric errors. The original code ignores light time, so
arrows from nights at different ranges become slightly inconsistent.

HelioLinC3D_GPU iterates:

1. \(r \leftarrow r(t')\) from the radial model, with \(t' = t\) at first,
2. \(\rho \leftarrow\) sphere intercept for \(r\),
3. \(t' \leftarrow t - \rho/c\),

twice (`lt_iter=2`). It converges to well under a millisecond. Arrow velocities use emission times, and
arrows are propagated from \(t'_i\) to \(t_\mathrm{ref}\). The χ² fit models light time in the same way.

## Self-consistent radial motion

A hypothesis fixes \(r_0\) and \(\dot r_0\) at \(t_\mathrm{ref}\), but detections are spread over the window.
HelioLinC3D uses \(r(t) = r_0 + \dot r_0 \Delta t + \tfrac12 \ddot r \Delta t^2\), where \(\ddot r\) is
either a grid dimension or taken from a circular orbit. HelioLinC3D_GPU instead integrates

\[
\ddot r = -\frac{GM}{r^2} + \frac{h^2}{r^3}
\]

with RK4. The only unknown is \(h\), the specific angular momentum. It starts at the circular value
\(\sqrt{GM r_0}\). After the first projection, each arrow has a position \(\mathbf P\) and velocity \(\mathbf v\),
so \(h \leftarrow \lvert \mathbf P \times \mathbf v \rvert\), and the projection is repeated. Two iterations are
enough in practice.

With the orbit's true \(h\), this model reproduces exact two-body \(r(t)\) to \(10^{-7}\) au over ±8 days
(see [validation](../validation.md)). The real benefit is for NEOs, whose \(\ddot r\) changes a lot within a
window.
