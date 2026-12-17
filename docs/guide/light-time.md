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

for every detection. The only unknown is \(h\), the specific angular momentum. It starts at the circular value
\(\sqrt{GM r_0}\). After the first projection, each arrow has a position \(\mathbf P\) and velocity \(\mathbf v\),
so \(h \leftarrow \lvert \mathbf P \times \mathbf v \rvert\), and the projection is repeated. Two iterations are
enough in practice.

The real benefit is for NEOs, whose \(\ddot r\) changes a lot within a window.

### Exact solution by Sundman regularisation (default)

With \(dt = r\,ds\) and the energy \(E = \tfrac12\dot r^2 + h^2/(2r^2) - GM/r\), the radial equation becomes the
linear oscillator

\[
\frac{d^2 r}{ds^2} + \beta\, r = GM, \qquad \beta = -2E ,
\]

in which \(h\) enters only through \(E\). With the Stumpff functions \(c_k(x)\) of \(x = \beta s^2\), valid for
every sign of \(E\),

\[
r(s) = r_0\, c_0 + r_0\dot r_0\, s\, c_1 + GM\, s^2 c_2, \qquad
t(s) - t_0 = r_0\, s\, c_1 + r_0\dot r_0\, s^2 c_2 + GM\, s^3 c_3 .
\]

The time equation (Kepler's equation in disguise: \(\sqrt{GM}\,s\) is the universal anomaly) is solved for \(s\) by
Laguerre–Conway iteration from \(s = \Delta t / r_0\), with \(dt/ds = r\) and \(d^2t/ds^2 = dr/ds\). Hyperbolic
rows also try Vallado's logarithmic start. Over a 14-night window the iteration stops after 2–3 steps; the result is
exact to rounding for any window length (tested to 2e-11 au against the universal-variable propagator for
\(\lvert\Delta t\rvert \le 400\) d, bound and unbound). Its cost is about that of 8 RK4 steps. This is
`--radial sundman` (`HelioLinC(radial='sundman')`), the default since 0.3.8.

### Runge–Kutta option

`--radial rk4` integrates the equation with classical fourth-order Runge–Kutta. `--rk4-steps auto` (default) uses
at most 0.875 days per step over the largest offset of a detection from \(t_\mathrm{ref}\), and at least 8 steps:
8 for a 14-night window, 18 for 30 nights, 35 for 60 nights. On the default hypothesis grid (h from 0.5 to 1.3
times circular) this keeps the error below \(10^{-6}\) au for windows up to 60 days; orbits that pass close to
perihelion inside a long window need more steps (`--rk4-steps N`) or the exact solution. Up to 0.3.7 the code
always used 8 steps; on a 14-night window the two methods give the same linkages.
