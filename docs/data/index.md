# Data formats

HelioLinC3D_GPU reads one table of detections and writes one table of candidate linkages. These pages define both
tables column by column, with units, reference frames, types and examples.

<div class="grid cards" markdown>

-   :material-table-arrow-right: **[Input format](input.md)**

    ---

    One row per detection: time, astrometry, observing night, and the observer's heliocentric position.

-   :material-table-arrow-left: **[Output format](output.md)**

    ---

    One row per candidate linkage: member detections, the hypothesis that found it, and the fitted orbit and χ².

-   :material-database-import: **[Rubin PPDB data](ppdb.md)**

    ---

    Convert DiaSource exports from the Rubin Prompt Products Database into the input format, with observer positions.

</div>

## Conventions

| Quantity | Convention |
| --- | --- |
| Time | Modified Julian Date (MJD) in the TDB time scale, as float64 |
| Angles | Degrees for RA and Dec. Arcseconds for astrometric uncertainties |
| Distance, velocity | au and au/day |
| Sky frame | Astrometric (ICRF) right ascension and declination |
| Cartesian frame | **Heliocentric ecliptic J2000.** This is ICRF rotated about the x axis by the J2000 obliquity, 84381.448″. It is used for observer positions and fitted states |
| Gravitational parameter | \(GM_\odot = k^2\) with the Gaussian constant \(k = 0.01720209895\), in au³/day² |
| Speed of light | 173.1446326846693 au/day |
