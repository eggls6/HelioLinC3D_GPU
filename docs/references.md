# References

## Citing HelioLinC3D_GPU

If you use this code, please cite the HelioLinC3D paper and the original HelioLinC paper:

> Cornwall, S., Heinze, A., Jurić, M., Moeyens, J., Engebreth, B., Holman, M., Payne, M. J., Lackner, M., &
> Eggl, S. 2026, *Tuning HelioLinC3D for LSST Inner Solar System Discoveries*, The Astronomical Journal (submitted)

> Holman, M. J., Payne, M. J., Blankley, P., Janssen, R., & Kuindersma, S. 2018, *HelioLinC: A Novel Approach to
> the Minor Planet Linking Problem*, The Astronomical Journal, 156, 135,
> [doi:10.3847/1538-3881/aad69a](https://doi.org/10.3847/1538-3881/aad69a)

```bibtex
@article{Cornwall2026,
  author  = {Cornwall, Samuel and Heinze, Aren and Juri{\'c}, Mario and Moeyens, Joachim and
             Engebreth, Ben and Holman, Matthew and Payne, Matthew J. and Lackner, Michael and Eggl, Siegfried},
  title   = {Tuning {HelioLinC3D} for {LSST} Inner Solar System Discoveries},
  journal = {The Astronomical Journal},
  year    = {2026},
  note    = {submitted}
}

@article{Holman2018,
  author  = {Holman, Matthew J. and Payne, Matthew J. and Blankley, Paul and Janssen, Ryan and Kuindersma, Scott},
  title   = {{HelioLinC}: A Novel Approach to the Minor Planet Linking Problem},
  journal = {The Astronomical Journal},
  volume  = {156},
  pages   = {135},
  year    = {2018},
  doi     = {10.3847/1538-3881/aad69a}
}
```

## HelioLinC and HelioLinC3D

- Holman, M. J., Payne, M. J., Blankley, P., Janssen, R., & Kuindersma, S. 2018, The Astronomical Journal, 156, 135,
  [doi:10.3847/1538-3881/aad69a](https://doi.org/10.3847/1538-3881/aad69a).
  The HelioLinC algorithm: heliocentric \((r, \dot r)\) hypotheses, arrows, propagation to a common epoch, and
  clustering.
- Eggl, S., Jurić, M., Moeyens, J., & Jones, L. 2020, Bulletin of the AAS, 52.
  HelioLinC3D, the three-dimensional variant this code follows.
- Heinze, A., Eggl, S., Jurić, M., et al. 2022, Bulletin of the AAS, 54.
  HelioLinC3D for LSST-scale data and the C++ implementation,
  [heliolinx](https://github.com/heliolinx/heliolinx).
- Cornwall, S., Heinze, A., Jurić, M., Moeyens, J., Engebreth, B., Holman, M., Payne, M. J., Lackner, M., &
  Eggl, S. 2026, The Astronomical Journal (submitted).
  HelioLinC3D tuned for LSST inner Solar System discoveries: hypothesis grids, clustering radius, and orbit-fit
  filtering.

## Orbit determination from short arcs

- Milani, A., Gronchi, G. F., de' Michieli Vitturi, M., & Knežević, Z. 2004, Celestial Mechanics and Dynamical
  Astronomy, 90, 57, [doi:10.1007/s10569-004-6593-5](https://doi.org/10.1007/s10569-004-6593-5).
  The admissible region, the basis of the cut to heliocentrically bound arrows.
- Farnocchia, D., Chesley, S. R., & Micheli, M. 2015, Icarus, 258, 18.
  Systematic ranging in JPL's Scout. It motivated the near-root and NEO treatment and the χ² ranking.
- Carpino, M., Milani, A., & Chesley, S. R. 2003, Icarus, 166, 248,
  [doi:10.1016/S0019-1035(03)00051-4](https://doi.org/10.1016/S0019-1035(03)00051-4).
  Astrometric error models, relevant to `sigma_arcsec`.

## Numerical methods

- Danby, J. M. A. 1988, *Fundamentals of Celestial Mechanics*, 2nd ed. (Richmond, VA: Willmann-Bell).
  Universal variables and Stumpff functions, used in the two-body propagator.
- Conway, B. A. 1986, Celestial Mechanics, 39, 199.
  The Laguerre iteration used to solve the universal Kepler equation.
- Levenberg, K. 1944, Quarterly of Applied Mathematics, 2, 164,
  [doi:10.1090/qam/10666](https://doi.org/10.1090/qam/10666).
- Marquardt, D. W. 1963, Journal of the Society for Industrial and Applied Mathematics, 11, 431,
  [doi:10.1137/0111030](https://doi.org/10.1137/0111030).
  Damped least squares, used for the batched orbit fit and χ² ranking.
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. 1996, in *Proceedings of the Second International Conference on
  Knowledge Discovery and Data Mining (KDD-96)*, 226.
  DBSCAN, the clustering criterion that the grid-hash implementation reproduces.

## Surveys, simulations and test data

- Ivezić, Ž., Kahn, S. M., Tyson, J. A., et al. 2019, The Astrophysical Journal, 873, 111,
  [doi:10.3847/1538-4357/ab042c](https://doi.org/10.3847/1538-4357/ab042c). The Rubin Observatory LSST.
- Jones, R. L., Slater, C. T., Moeyens, J., et al. 2018, Icarus, 303, 181,
  [doi:10.1016/j.icarus.2017.11.033](https://doi.org/10.1016/j.icarus.2017.11.033). LSST Solar System science and cadence.
- Vereš, P., & Chesley, S. R. 2017, The Astronomical Journal, 154, 13,
  [doi:10.3847/1538-3881/aa73d0](https://doi.org/10.3847/1538-3881/aa73d0). LSST NEO linking simulations, the
  source of the example data shipped with HelioLinC3D.
- Merritt, S. R., Fedorets, G., Schwamb, M. E., et al. 2025, *Sorcha: A Solar System Survey Simulator for the Legacy
  Survey of Space and Time*, arXiv, [doi:10.48550/arXiv.2506.02804](https://doi.org/10.48550/arXiv.2506.02804).
  The `baseline_v2.0_1yr` cadence used in the [LSST example](examples/lsst.md) comes from the Sorcha package.
- Nesvorný, D., Vokrouhlický, D., Shelly, F., et al. 2024, Icarus, 417, 116110,
  [doi:10.1016/j.icarus.2024.116110](https://doi.org/10.1016/j.icarus.2024.116110). NEOMOD. The NEO population in
  the LSST example only resembles it (see [LSST cadence](examples/lsst.md)).

## Software

- Okuta, R., Unno, Y., Nishino, D., Hido, S., & Loomis, C. 2017, *CuPy: A NumPy-Compatible Library for NVIDIA GPU
  Calculations*, in Proceedings of the Workshop on Machine Learning Systems (LearningSys) at NIPS 2017.
- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. 2020, Nature, 585, 357,
  [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2). NumPy.
- Virtanen, P., Gommers, R., Oliphant, T. E., et al. 2020, Nature Methods, 17, 261,
  [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2). SciPy (KD-tree, sparse graphs).
- McKinney, W. 2010, in *Proceedings of the 9th Python in Science Conference*, 56. pandas.
- Astropy Collaboration, Price-Whelan, A. M., Lim, P. L., et al. 2022, The Astrophysical Journal, 935, 167,
  [doi:10.3847/1538-4357/ac7c74](https://doi.org/10.3847/1538-4357/ac7c74). Observer positions in the examples.
- Acton, C. H. 1996, Planetary and Space Science, 44, 65,
  [doi:10.1016/0032-0633(95)00107-7](https://doi.org/10.1016/0032-0633(95)00107-7). SPICE, the reference for the
  propagator tests.
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. 2011, Journal of Machine Learning Research, 12, 2825.
  scikit-learn, the reference for the clustering tests.
