# Command line

Installing the package provides the `heliolinc3d-gpu` command with twelve subcommands. The help text below is from version 0.2.27.

## heliolinc3d-gpu simulate

```text
usage: heliolinc3d-gpu simulate [-h] [--n-mba N_MBA] [--n-neo N_NEO] [--n-iso N_ISO] [--n-comet N_COMET]
                                [--stations {1,2}] [--false-per-visit FALSE_PER_VISIT] [--field-deg FIELD_DEG]
                                [--seed SEED]
                                output

positional arguments:
  output                CSV file to write

options:
  -h, --help            show this help message and exit
  --n-mba N_MBA         main-belt objects (default: 200)
  --n-neo N_NEO         near-Earth objects (default: 20)
  --n-iso N_ISO         interstellar objects (hyperbolic, 10-60 km/s excess speed) (default: 0)
  --n-comet N_COMET     near-parabolic comets (|1/a| < 0.002 /au, either sign) (default: 0)
  --stations {1,2}      1: Earth; 2: Earth + L2-like (default: 1)
  --false-per-visit FALSE_PER_VISIT
                        false detections per visit (default: 200)
  --field-deg FIELD_DEG
                        field half-width [deg] (default: 8.0)
  --seed SEED           random seed (default: 1)
```

## heliolinc3d-gpu ppdb

Converts Rubin PPDB detections into the input format. See [Rubin PPDB data](../data/ppdb.md).

```text
usage: heliolinc3d-gpu ppdb [-h] [-o OUTPUT] [--id-column ID_COLUMN] [--min-snr MIN_SNR]
                            [--min-reliability MIN_RELIABILITY] [--keep-negative] [--drop-dipoles] [--keep-flagged]
                            [--sigma-floor SIGMA_FLOOR] [--sigma-default SIGMA_DEFAULT] [--site LON LAT HEIGHT]
                            [--ephemeris EPHEMERIS] [--product PRODUCT] [--truth TRUTH [TRUTH ...]]
                            [--truth-radius TRUTH_RADIUS] [--static-nights STATIC_NIGHTS] [--drop-known]
                            [--static-match {auto,id,position}] [--static-radius STATIC_RADIUS]
                            [--chunksize CHUNKSIZE] [--workers WORKERS]
                            inputs [inputs ...]

positional arguments:
  inputs                PPDB tables: CSV (.csv, .csv.gz) or parquet files, or parquet dataset directories (globs
                        allowed)

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   output .parquet or .csv (default: detections.parquet)
  --id-column ID_COLUMN
                        column used as obsId; auto: obsid if present, else diaSourceId (default: auto)
  --min-snr MIN_SNR     drop detections with snr below this; no cut if unset
  --min-reliability MIN_RELIABILITY
                        drop detections with reliability below this; no cut if unset
  --keep-negative       keep negative difference-image sources
  --drop-dipoles        drop dipole sources
  --keep-flagged        keep sources with centroid/pixel flags set
  --sigma-floor SIGMA_FLOOR
                        systematic error added in quadrature [arcsec]; 0.05 gives chi2_red ~ 1 on Rubin PPDB data
                        (default: 0.05)
  --sigma-default SIGMA_DEFAULT
                        sigma where raErr/decErr are missing [arcsec] (default: 0.1)
  --site LON LAT HEIGHT
                        observatory east longitude [deg], latitude [deg], height [m] (default: [-70.749417,
                        -30.244639, 2663.0])
  --ephemeris EPHEMERIS
                        astropy ephemeris: builtin, or de440 (downloads a kernel) (default: builtin)
  --product PRODUCT     Rubin data product for the ADES obsSubID LSST-<product>-<diaSourceId>, e.g. DP2-DS (default:
                        AP-DS)
  --truth TRUTH [TRUTH ...]
                        PPDB Solar System tables (visit, ra, dec, designation) that label detections as known objects
                        in a truth column obj, for findability and scoring
  --truth-radius TRUTH_RADIUS
                        match radius for --truth [arcsec] (default: 1.0)
  --static-nights STATIC_NIGHTS
                        drop static sources seen at the same place on this many nights or more (2 is a good choice for
                        DP2); 0 keeps them
  --drop-known          drop detections already associated with a known Solar System object (ssObjectId set); known
                        objects then no longer appear as linkages (default: False)
  --static-match {auto,id,position}
                        how a static source is recognised: id = same diaObjectId, position = within --static-radius;
                        auto = id when diaObjectId is present (default: auto)
  --static-radius STATIC_RADIUS
                        match radius for --static-match position [arcsec] (default: 1.0)
  --chunksize CHUNKSIZE
                        rows read at a time (default: 1000000)
  --workers WORKERS     processes converting input files in parallel (one per file, or per data file of a parquet
                        dataset directory); the output does not depend on it (default: 1)
```

## heliolinc3d-gpu link

```text
usage: heliolinc3d-gpu link [-h] [-o OUTPUT] [--r-min R_MIN] [--r-max R_MAX] [--n-r N_R] [--rdot-max RDOT_MAX]
                            [--n-rdot N_RDOT] [--roots {1,-1} [{1,-1} ...]] [--tref TREF] [--no-light-time]
                            [--sc-iter SC_ITER] [--dtmin DTMIN] [--dtmax DTMAX] [--ratemax-deg RATEMAX_DEG]
                            [--ratemin-deg RATEMIN_DEG] [--batch-pairs BATCH_PAIRS] [--rate-range MIN MAX]
                            [--rate-bands RATE_BANDS] [--rate-edges RATE [RATE ...]] [--rate-overlap RATE_OVERLAP]
                            [--tracklet-workers TRACKLET_WORKERS] [--drop-known] [--thin-gap THIN_GAP] [--thin-repeats THIN_REPEATS]
                            [--reattach-arcsec REATTACH_ARCSEC] [--cross-station] [--max-baseline MAX_BASELINE]
                            [--rho-floor RHO_FLOOR] [--cr CR] [--rate-index {auto,on,off}] [--radial {sundman,rk4}]
                            [--rk4-steps auto|N] [--vinf-max KM_S] [--rho-min AU] [--cr-scale {down,range,off}] [--fixed-radius]
                            [--tscale TSCALE] [--min-samples MIN_SAMPLES] [--min-nights MIN_NIGHTS]
                            [--split-levels SPLIT_LEVELS] [--trim TRIM] [--var-limit VAR_LIMIT]
                            [--chi2-iters CHI2_ITERS] [--chi2-max CHI2_MAX] [--chi2-max-3night CHI2_MAX_3NIGHT]
                            [--min-motion ARCSEC_PER_H] [--min-motion-nsigma MIN_MOTION_NSIGMA] [--keep-overlaps]
                            [--window-nights WINDOW_NIGHTS] [--step-nights STEP_NIGHTS]
                            [--merge {union,subset,exact,none}] [--merge-chi2 MERGE_CHI2] [--device {auto,gpu,cpu}]
                            [--workers WORKERS] [--hyp-split auto|N] [--gpus GPUS] [-v]
                            [--progress {auto,bar,log,off}] [--progress-interval PROGRESS_INTERVAL]
                            detections

positional arguments:
  detections            .csv/.csv.gz/.parquet with obsId,time,RA,DEC,night,x_obs,y_obs,z_obs

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   .csv, .parquet or .pkl (default: linkages.csv)

hypotheses:
  --r-min R_MIN         smallest r [au] (default: 0.8)
  --r-max R_MAX         largest r [au] (default: 4.0)
  --n-r N_R             number of log-spaced r values (default: 20)
  --rdot-max RDOT_MAX   largest |rdot| [au/day] (default: 0.02)
  --n-rdot N_RDOT       number of rdot values (default: 9)
  --roots {1,-1} [{1,-1} ...]
                        sphere roots: 1 far, -1 near (default: [1, -1])
  --tref TREF           reference epoch [MJD]; middle of the window if unset

physics:
  --no-light-time       disable light-time correction
  --sc-iter SC_ITER     self-consistency iterations of r(t) (default: 2)

tracklets:
  --dtmin DTMIN         min pair separation [day]; 5 min if unset
  --dtmax DTMAX         max pair separation [day]; 2 h if unset
  --ratemax-deg RATEMAX_DEG
                        max rate [deg/day]; 3 if unset
  --ratemin-deg RATEMIN_DEG
                        min rate [deg/day]; 0.001 if unset
  --batch-pairs BATCH_PAIRS
                        tracklets per GPU batch in each hypothesis: auto = a quarter of the free GPU memory (as CuPy
                        reports it) at ~2 kB per tracklet; a number; or 0 for all at once (default: auto)
  --rate-range MIN MAX  tracklet rate range [deg/day]; 0.001 3 if unset (same as --ratemin-deg/--ratemax-deg)
  --rate-bands RATE_BANDS
                        link the tracklets in this many rate bands, one after another, with equal numbers of tracklets
                        per band; bounds memory per hypothesis (default: 1)
  --rate-edges RATE [RATE ...]
                        explicit rate band edges [deg/day] instead of --rate-bands, e.g. 0.001 0.1 0.3 1 3
  --rate-overlap RATE_OVERLAP
                        neighbouring rate bands overlap by this factor (band k: edge_k/(1+f) .. edge_k+1*(1+f)), so an
                        object whose rate changes by less keeps all its tracklets in one band (default: 0.5)
  --tracklet-workers TRACKLET_WORKERS
                        processes for building tracklets, one night per task (0: all CPUs); with --window-nights the
                        tracklets of every night are built once and reused by all windows
  --drop-known          do not link detections already associated with a known Solar System object (ssObjectId
                        set); same as ppdb --drop-known, for an existing detection file (default: False)
  --thin-gap THIN_GAP   deep-drilling thinning: window [min] in which at most --thin-repeats exposures of one field
                        are linked; 0 keeps all (default: 30.0)
  --thin-repeats THIN_REPEATS
                        exposures of one field linked per --thin-gap window (default: 3)
  --reattach-arcsec REATTACH_ARCSEC
                        add thinned detections back to linkages whose orbit passes within this [arcsec]; 0 disables
                        (default: 1.0)
  --cross-station       also pair detections of different stations
  --max-baseline MAX_BASELINE
                        max station separation [au]
  --rho-floor RHO_FLOOR
                        closest range [au] for the cross-station parallax widening; 0.05 if unset

clustering and filtering:
  --cr CR               clustering radius [au] at 1 au range (default: 0.002)
  --rate-index {auto,on,off}
                        with several tracklet batches, sort them by sky rate once so each hypothesis streams only
                        tracklets that can pass its speed pre-selection (same results). auto: on a GPU when the index
                        (12 bytes per tracklet) fits in a quarter of the free RAM (default: auto)
  --radial {sundman,rk4}
                        solution of the radial Kepler equation r'' = -GM/r^2 + h^2/r^3 for r(t): sundman (default) is
                        exact for any window length (Sundman regularisation + Laguerre-Conway iteration); rk4 uses
                        fixed Runge-Kutta steps (see --rk4-steps) (default: sundman)
  --rk4-steps auto|N    steps of --radial rk4. auto (default): at most 0.875 days per step over the window (8 for a
                        14-night window, at least 8); or a fixed number (default: auto)
  --vinf-max KM_S       also admit unbound arrows up to this hyperbolic excess speed [km/s] (v^2 < 2GM/r + vinf^2); 0
                        keeps bound orbits only. For dedicated comet/interstellar-object searches, with a wider
                        --rdot-max (see the Unbound objects guide)
  --rho-min AU          drop arrows with a detection closer than this to the observer [au]; 0 (default) keeps all.
                        0.02 (about 8 lunar distances) removes the very slow hypotheses whose r(t) crosses the
                        observer's distance from the Sun, at the price of objects that close (default: 0.0)
  --cr-scale {down,range,off}
                        scale the clustering radius with the median range rho of each hypothesis: down = cr*min(1,
                        rho) (close objects only), range = cr*rho (also distant objects: Centaurs, giant-planet
                        Trojans, TNOs), off = cr (default: down)
  --fixed-radius        same as --cr-scale off
  --tscale TSCALE       velocity scale [day]; a quarter of the window if unset
  --min-samples MIN_SAMPLES
                        DBSCAN min_samples (default: 3)
  --min-nights MIN_NIGHTS
                        minimum distinct nights per linkage (default: 3)
  --split-levels SPLIT_LEVELS
                        re-cluster clusters holding two detections of one exposure with half the radius, up to this
                        many times (default: 3)
  --trim TRIM           tail fraction trimmed from the mean state (default: 0.25)
  --var-limit VAR_LIMIT
                        max cluster position spread [au^2]; no limit if unset
  --chi2-iters CHI2_ITERS
                        maximum Levenberg-Marquardt iterations (default: 100)
  --chi2-max CHI2_MAX   keep linkages with chi2_red below this; a negative value keeps all (default: 10.0)
  --chi2-max-3night CHI2_MAX_3NIGHT
                        stricter chi2_red limit for linkages spanning exactly 3 nights; a negative value disables
                        (default: 2.0)
  --min-motion ARCSEC_PER_H
                        drop linkages moving slower than this on the sky (static sources); 0 turns the cut off. Bound
                        objects out to 300 au move at least ~0.1"/h; turn it off when looking for objects near their
                        stationary points (default: 0.05)
  --min-motion-nsigma MIN_MOTION_NSIGMA
                        drop only if rate + N sigma is still below --min-motion (default: 3.0)
  --keep-overlaps       keep linkages that share detections (default: exclusive, best linkage first)

rolling windows:
  --window-nights WINDOW_NIGHTS
                        link in rolling windows of this many nights; one window over all data if unset
  --step-nights STEP_NIGHTS
                        shift between rolling windows [nights] (default: 1)
  --merge {union,subset,exact,none}
                        combine windows: join overlapping linkages into refitted arcs (union), drop contained subsets
                        (subset), drop repeated sets (exact), or keep all (default: union)
  --merge-chi2 MERGE_CHI2
                        merging only among linkages below this chi2_red; joined arcs must also fit below it (default:
                        10.0)

execution:
  --device {auto,gpu,cpu}
                        array backend (default: auto)
  --workers WORKERS     CPU processes: over hypotheses, or over windows when rolling (and over the hypotheses of each
                        window when there are fewer than ~4 windows per process; see --hyp-split); ignored on GPU
                        (default: 1)
  --hyp-split auto|N    rolling windows on CPU processes: cut the hypotheses of every window into N chunks that run on
                        any process (1: whole windows only). auto: split only when there are fewer than ~4 windows per
                        process. Same linkages either way (default: auto)
  --gpus GPUS           GPUs to use, one process each: 'all' or ids like 0,1,2 (windows, or without windows
                        hypotheses, are spread over them); default: the current GPU only
  -v, --verbose         extra per-window and per-hypothesis lines
  --progress {auto,bar,log,off}
                        progress with ETA on stderr: a bar on a terminal (auto), a line every --progress-interval
                        seconds (log, the auto choice when stderr is a file), or none (default: auto)
  --progress-interval PROGRESS_INTERVAL
                        seconds between progress lines in log mode (default: 30.0)
```

## heliolinc3d-gpu motion

Adds the apparent sky rate of each linkage to an existing result and drops linkages that do not move
(static sources; 0.05″/h by default, `--min-motion 0` keeps them). `link` applies the same cut while linking. See
[Purity and dense cadence](../guide/purity.md#static-sources-and-the-minimum-motion-cut).

```text
usage: heliolinc3d-gpu motion [-h] -o OUTPUT [--min-motion ARCSEC_PER_H]
                              [--min-motion-nsigma MIN_MOTION_NSIGMA]
                              detections result

positional arguments:
  detections            linker input detections
  result                output of heliolinc3d-gpu link

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   .csv, .parquet or .pkl
  --min-motion ARCSEC_PER_H
                        drop linkages moving slower than this on the sky (static sources); 0 turns
                        the cut off. Bound objects out to 300 au move at least ~0.1"/h; turn it
                        off when looking for objects near their stationary points (default: 0.05)
  --min-motion-nsigma MIN_MOTION_NSIGMA
                        drop only if rate + N sigma is still below --min-motion (default: 3.0)
```

## heliolinc3d-gpu evaluate

```text
usage: heliolinc3d-gpu evaluate [-h] [--min-nights MIN_NIGHTS] detections result

positional arguments:
  detections            detections with truth column obj
  result                output of heliolinc3d-gpu link

options:
  -h, --help            show this help message and exit
  --min-nights MIN_NIGHTS
                        nights needed to count an object as findable (default: 3)
```

## heliolinc3d-gpu difi

Findable objects, completeness and purity. See [Findability and scoring](../guide/findability.md).

```text
usage: heliolinc3d-gpu difi [-h] [-o OUTPUT] [--format {csv,parquet}]
                            [--metric {tracklets,singletons,sarc}] [--min-nights MIN_NIGHTS]
                            [--tracklet-min-obs TRACKLET_MIN_OBS]
                            [--max-obs-separation MAX_OBS_SEPARATION]
                            [--min-angular-sep MIN_ANGULAR_SEP] [--min-obs MIN_OBS]
                            [--min-nightly-obs MIN_NIGHTLY_OBS] [--window-nights WINDOW_NIGHTS]
                            [--contamination CONTAMINATION] [--linkage-min-obs LINKAGE_MIN_OBS]
                            [--chi2-cuts CHI2_CUTS [CHI2_CUTS ...]]
                            detections [result]

positional arguments:
  detections            detections with truth column obj
  result                output of heliolinc3d-gpu link; findability only if omitted

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   prefix for <prefix>_objects.<fmt> and <prefix>_linkages.<fmt>
  --format {csv,parquet}
                        file format of the -o tables (default: csv)

findability:
  --metric {tracklets,singletons,sarc}
                        tracklets: tracklets on min-nights nights; singletons: min-obs detections
                        on min-nights nights; sarc: the detection pattern of the Rubin SARC
                        criteria (other options ignored) (default: tracklets)
  --min-nights MIN_NIGHTS
                        nights needed (default: 3)
  --tracklet-min-obs TRACKLET_MIN_OBS
                        detections per tracklet (default: 2)
  --max-obs-separation MAX_OBS_SEPARATION
                        max time between tracklet detections [h] (default: 1.5)
  --min-angular-sep MIN_ANGULAR_SEP
                        min tracklet motion [arcsec] (default: 1.0)
  --min-obs MIN_OBS     detections needed (singletons metric) (default: 6)
  --min-nightly-obs MIN_NIGHTLY_OBS
                        detections per night when exactly min-nights nights (singletons metric)
                        (default: 1)
  --window-nights WINDOW_NIGHTS
                        pattern must fit in this many consecutive nights; whole data set if unset

linkage scoring:
  --contamination CONTAMINATION
                        max contamination of a found linkage [%] (default: 20.0)
  --linkage-min-obs LINKAGE_MIN_OBS
                        detections of the object needed in a linkage (default: 6)
  --chi2-cuts CHI2_CUTS [CHI2_CUTS ...]
                        chi2_red limits to report (default: [inf, 10.0])
```

## heliolinc3d-gpu sarc

Checks linkages against the Rubin SARC and MPC ITF-to-ITF criteria. See [Submitting to the MPC](../guide/submission.md).

```text
usage: heliolinc3d-gpu sarc [-h] [--chi2-max CHI2_MAX] [--sigma {catalog,linker}]
                            [--known-column KNOWN_COLUMN] [-o OUTPUT]
                            detections result

positional arguments:
  detections            detections (from heliolinc3d-gpu ppdb)
  result                output of heliolinc3d-gpu link

options:
  -h, --help            show this help message and exit
  --chi2-max CHI2_MAX   only check linkages with linker chi2_red below this (purity: 1 gave no
                        mixed linkages on PPDB data) (default: 1.6)
  --sigma {catalog,linker}
                        uncertainties for chi2/dof: ADES catalog errors with 0.01" floor, or
                        sigma_arcsec (default: catalog)
  --known-column KNOWN_COLUMN
                        detection column naming already-attributed objects; such linkages fail
                        (e.g. obj)
  -o, --output OUTPUT   per-linkage report (.csv, .parquet, .pkl) (default: sarc.csv)
```

## heliolinc3d-gpu ades

Writes linkages that pass as ADES PSV for Rubin (X05), in batches that Rubin's ssp-vet accepts. See [Submitting to the MPC](../guide/submission.md).

```text
usage: heliolinc3d-gpu ades [-h] [--chi2-max CHI2_MAX] [--sigma {catalog,linker}]
                            [--known-column KNOWN_COLUMN] [-o OUTPUT] --submitter SUBMITTER
                            --institution INSTITUTION [--measurer MEASURER] [--funding FUNDING]
                            [--comment COMMENT] [--trksub-prefix TRKSUB_PREFIX]
                            [--trksub-start TRKSUB_START] [--all] [--max-objects MAX_OBJECTS]
                            [--max-mb MAX_MB] [--no-vet]
                            detections result

positional arguments:
  detections            detections (from heliolinc3d-gpu ppdb)
  result                output of heliolinc3d-gpu link

options:
  -h, --help            show this help message and exit
  --chi2-max CHI2_MAX   only check linkages with linker chi2_red below this (purity: 1 gave no
                        mixed linkages on PPDB data) (default: 1.6)
  --sigma {catalog,linker}
                        uncertainties for chi2/dof: ADES catalog errors with 0.01" floor, or
                        sigma_arcsec (default: catalog)
  --known-column KNOWN_COLUMN
                        detection column naming already-attributed objects; such linkages fail
                        (e.g. obj)
  -o, --output OUTPUT   ADES PSV file (default: submission.psv)
  --submitter SUBMITTER
                        submitter name, e.g. "A. Astronomer"
  --institution INSTITUTION
                        submitter institution
  --measurer MEASURER   measurer name (repeat); the submitter if unset
  --funding FUNDING     fundingSource header line
  --comment COMMENT     header comment naming the data product used (default: Rubin Prompt
                        Products Database DiaSources)
  --trksub-prefix TRKSUB_PREFIX
                        personal trkSub prefix (trkSubs have 8 characters) (default: HL)
  --trksub-start TRKSUB_START
                        first trkSub number; continue across batches
  --all                 write every linkage, not only SARC-passing ones
  --max-objects MAX_OBJECTS
                        objects per ADES file (ssp-vet limit) (default: 10000)
  --max-mb MAX_MB       MB per ADES file (ssp-vet limit) (default: 100.0)
  --no-vet              skip the check that every X05 row matches a catalogue detection
```

## heliolinc3d-gpu submit

The whole submission pipeline: SARC check, known objects (JPL), X05 reports (Small Body Explorer) and ADES batches. See [Submitting to the MPC](../guide/submission.md#the-submission-pipeline).

```text
usage: heliolinc3d-gpu submit [-h] [--chi2-max CHI2_MAX] [--sigma {catalog,linker}]
                              [--known-column KNOWN_COLUMN] [-o OUTPUT] [--submitter SUBMITTER]
                              [--institution INSTITUTION] [--measurer MEASURER]
                              [--funding FUNDING] [--comment COMMENT]
                              [--trksub-prefix TRKSUB_PREFIX] [--trksub-start TRKSUB_START]
                              [--known {skip,designated}] [--no-identify] [--radius RADIUS]
                              [--per-link PER_LINK] [--mpc-code MPC_CODE] [--no-x05]
                              [--x05-since X05_SINCE] [--cache CACHE] [--max-objects MAX_OBJECTS]
                              [--max-mb MAX_MB]
                              detections result

positional arguments:
  detections            detections (from heliolinc3d-gpu ppdb)
  result                output of heliolinc3d-gpu link

options:
  -h, --help            show this help message and exit
  --chi2-max CHI2_MAX   only check linkages with linker chi2_red below this (purity: 1 gave no
                        mixed linkages on PPDB data) (default: 1.6)
  --sigma {catalog,linker}
                        uncertainties for chi2/dof: ADES catalog errors with 0.01" floor, or
                        sigma_arcsec (default: catalog)
  --known-column KNOWN_COLUMN
                        detection column naming already-attributed objects; such linkages fail
                        (e.g. obj)
  -o, --output OUTPUT   output directory (default: submission)
  --submitter SUBMITTER
                        submitter name; without it only the report is written
  --institution INSTITUTION
                        submitter institution
  --measurer MEASURER   measurer name (repeat); the submitter if unset
  --funding FUNDING     fundingSource header line
  --comment COMMENT     header comment naming the data product used (default: Rubin Prompt
                        Products Database DiaSources)
  --trksub-prefix TRKSUB_PREFIX
                        personal trkSub prefix (trkSubs have 8 characters) (default: HL)
  --trksub-start TRKSUB_START
                        first trkSub number; continue across batches
  --known {skip,designated}
                        known objects not yet reported by X05 for these dates: leave out, or write
                        known.psv with permID/provID (default: skip)
  --no-identify         do not look up known objects (JPL sb_ident)
  --radius RADIUS       identification radius [arcsec] (default: 2.0)
  --per-link PER_LINK   exposures per linkage to check against JPL (default: 1)
  --mpc-code MPC_CODE   observatory code of the detections (default: X05)
  --no-x05              do not check X05 reports (sbx.dirac.dev)
  --x05-since X05_SINCE
                        only X05 submissions sent on or after this date (YYYY-MM-DD)
  --cache CACHE         cache directory for JPL answers (default OUTPUT/cache)
  --max-objects MAX_OBJECTS
                        objects per ADES file (ssp-vet limit) (default: 10000)
  --max-mb MAX_MB       MB per ADES file (ssp-vet limit) (default: 100.0)
```

## heliolinc3d-gpu orbits

Writes observations and the linker's orbits as inputs for find_orb, GRSS and layup. See [Orbits and orbit fitters](../guide/orbit-fitters.md).

```text
usage: heliolinc3d-gpu orbits [-h] [-o OUTPUT]
                              [--fitter {find_orb,grss,layup} [{find_orb,grss,layup} ...]]
                              [--chi2-max CHI2_MAX] [--trksub-prefix TRKSUB_PREFIX]
                              [--trksub-start TRKSUB_START]
                              detections result

positional arguments:
  detections            detections (from heliolinc3d-gpu ppdb)
  result                output of heliolinc3d-gpu link

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   output directory (one subdirectory per fitter) (default: orbits)
  --fitter {find_orb,grss,layup} [{find_orb,grss,layup} ...]
                        fitters to write inputs for (default: ['find_orb', 'grss', 'layup'])
  --chi2-max CHI2_MAX   only linkages with chi2_red below this (default: 1.6)
  --trksub-prefix TRKSUB_PREFIX
                        trkSub prefix; with the same prefix, start and --chi2-max as `ades --all`
                        the trkSubs match (default: HL)
  --trksub-start TRKSUB_START
                        first trkSub number
```

## heliolinc3d-gpu find-orb

Builds find_orb's `fo` from GitHub (`install`), or fits linkages with it in parallel and judges the fits (`fit`).
See [Pipeline: PPDB to known and new objects](../guide/pipeline.md).

```text
usage: heliolinc3d-gpu find-orb install [-h] [--prefix PREFIX] [--src SRC] [--update] [--jobs JOBS]

options:
  -h, --help       show this help message and exit
  --prefix PREFIX  install directory (bin/, lib/, share/findorb/data/) (default:
                   ~/.heliolinc3d_gpu/find_orb)
  --src SRC        source checkouts (default PREFIX/src)
  --update         git pull existing checkouts first
  --jobs JOBS      parallel make jobs (default: 4)
```

```text
usage: heliolinc3d-gpu find-orb fit [-h] [-o OUTPUT] [--chi2-max CHI2_MAX] [--fo FO] [--fo-data FO_DATA]
                                    [--workers WORKERS] [--timeout TIMEOUT] [--jpl-eph JPL_EPH]
                                    [--max-rms MAX_RMS] [--outlier-arcsec OUTLIER_ARCSEC]
                                    [--max-outliers MAX_OUTLIERS] [--allow-unbound]
                                    [--trksub-prefix TRKSUB_PREFIX] [--trksub-start TRKSUB_START]
                                    detections result

positional arguments:
  detections            detections (from heliolinc3d-gpu ppdb)
  result                output of heliolinc3d-gpu link

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   output directory (default: find_orb)
  --chi2-max CHI2_MAX   only linkages with chi2_red below this (default: 1.6)
  --fo FO               fo binary (default: the installed one, then fo on PATH)
  --fo-data FO_DATA     find_orb data directory (default: next to fo, then ~/.find_orb)
  --workers WORKERS     parallel runs (default: CPUs, at most 8)
  --timeout TIMEOUT     seconds per run (default: 300)
  --jpl-eph JPL_EPH     JPL DE ephemeris file
  --max-rms MAX_RMS     largest RMS residual [arcsec] (default: 0.3)
  --outlier-arcsec OUTLIER_ARCSEC
                        residual above which an observation counts as an outlier [arcsec] (if also above 3
                        sigma) (default: 0.5)
  --max-outliers MAX_OUTLIERS
                        largest fraction of outliers in an accepted fit (default: 0.1)
  --allow-unbound       accept significantly unbound fits (e - 3 sigma_e >= 1)
  --trksub-prefix TRKSUB_PREFIX
                        trkSub prefix (default: HL)
  --trksub-start TRKSUB_START
                        first trkSub number
```

## heliolinc3d-gpu pipeline

PPDB tables to known and new objects in one command: conversion, linking, find_orb fits, identification. See
[Pipeline: PPDB to known and new objects](../guide/pipeline.md).

```text
usage: heliolinc3d-gpu pipeline [-h] [-o OUTPUT] [--detections DETECTIONS] [--ppdb-args PPDB_ARGS]
                                [--ppdb-workers PPDB_WORKERS] [--link-args LINK_ARGS] [--chi2-max CHI2_MAX] [--fo FO]
                                [--fo-data FO_DATA] [--fo-prefix FO_PREFIX] [--no-install] [--fo-workers FO_WORKERS]
                                [--fo-timeout FO_TIMEOUT] [--jpl-eph JPL_EPH] [--max-rms MAX_RMS]
                                [--outlier-arcsec OUTLIER_ARCSEC] [--max-outliers MAX_OUTLIERS] [--allow-unbound]
                                [--no-identify] [--jpl-all] [--radius RADIUS] [--per-link PER_LINK]
                                [--mpc-code MPC_CODE] [--label-fraction LABEL_FRACTION]
                                [--trksub-prefix TRKSUB_PREFIX] [--trksub-start TRKSUB_START] [--submitter SUBMITTER]
                                [--institution INSTITUTION] [--force] [--redo {ppdb,link,find_orb,identify,classify}]
                                [inputs ...]

positional arguments:
  inputs                PPDB tables: CSV or parquet files, or parquet dataset directories

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   output directory (default: pipeline)
  --detections DETECTIONS
                        use this linker input (from heliolinc3d-gpu ppdb) instead of converting INPUTS
  --ppdb-args PPDB_ARGS
                        extra options for heliolinc3d-gpu ppdb, as one string (default: )
  --ppdb-workers PPDB_WORKERS
                        processes converting PPDB input files in parallel (ppdb --workers; "--workers N" in --ppdb-
                        args takes precedence) (default: 8)
  --link-args LINK_ARGS
                        options for heliolinc3d-gpu link, as one string (e.g. "--window-nights 14 --device gpu")
                        (default: --window-nights 14)
  --chi2-max CHI2_MAX   fit and report only linkages with chi2_red below this (default: 1.6)

find_orb:
  --fo FO               find_orb fo binary; default: FO_PREFIX/bin/fo, then fo on PATH
  --fo-data FO_DATA     find_orb data directory; default: next to fo, then ~/.find_orb
  --fo-prefix FO_PREFIX
                        where find_orb is installed if missing (default: ~/.heliolinc3d_gpu/find_orb)
  --no-install          fail instead of building find_orb when it is missing
  --fo-workers FO_WORKERS
                        parallel find_orb runs (default: CPUs, at most 8)
  --fo-timeout FO_TIMEOUT
                        seconds per find_orb run (default: 300)
  --jpl-eph JPL_EPH     JPL DE ephemeris file for find_orb (e.g. linux_p1550p2650.440)
  --max-rms MAX_RMS     largest find_orb RMS residual [arcsec] (default: 0.3)
  --outlier-arcsec OUTLIER_ARCSEC
                        residual above which an observation counts as an outlier [arcsec] (if also above 3 sigma)
                        (default: 0.5)
  --max-outliers MAX_OUTLIERS
                        largest fraction of outliers in an accepted fit (default: 0.1)
  --allow-unbound       accept significantly unbound fits (e - 3 sigma_e >= 1)

identification:
  --no-identify         no JPL sb_ident look-up (PPDB labels only)
  --jpl-all             check every linkage with JPL, also those already identified by a PPDB label
  --radius RADIUS       identification radius [arcsec] (default: 2.0)
  --per-link PER_LINK   exposures per linkage checked against JPL (default: 1)
  --mpc-code MPC_CODE   observatory code of the detections (default: X05)
  --label-fraction LABEL_FRACTION
                        a PPDB label identifies a linkage if it covers at least this fraction of its detections
                        (default: 0.9)

output:
  --trksub-prefix TRKSUB_PREFIX
                        trkSub prefix of the linkages (default: HL)
  --trksub-start TRKSUB_START
                        first trkSub number
  --submitter SUBMITTER
                        ADES submitter name in new.psv (default: HelioLinC3D_GPU user)
  --institution INSTITUTION
                        ADES institution in new.psv (default: unknown)

re-running:
  --force               redo every step
  --redo {ppdb,link,find_orb,identify,classify}
                        redo this step and the ones after it
```

## Examples

```bash
# Rubin PPDB export -> linker input, then link a season in rolling windows
heliolinc3d-gpu ppdb "ppdb_*.parquet" -o det.parquet --min-reliability 0.5
heliolinc3d-gpu link det.parquet -o links.parquet --window-nights 14 --workers 8

# how many objects were findable, and how many were found
heliolinc3d-gpu ppdb "ppdb_*.parquet" -o det.parquet --truth ssobjects.parquet
heliolinc3d-gpu difi det.parquet links.parquet --window-nights 14 -o score

# check against the Rubin SARC criteria and write ADES
heliolinc3d-gpu ades det.parquet links.parquet -o batch1.psv --submitter "A. Astronomer" --institution "Example U."

# full pipeline: SARC, known objects, X05 reports, ssp-vet compatible ADES batches
heliolinc3d-gpu submit det.parquet links.parquet -o batch1 --submitter "A. Astronomer" --institution "Example U." \
    --trksub-prefix AA

# inputs for find_orb, GRSS and layup, with the linker's orbits as starting guesses
heliolinc3d-gpu orbits det.parquet links.parquet -o orbits --trksub-prefix AA

# everything in one go: PPDB tables -> linkages -> find_orb -> known.csv, new.csv, rejected.csv
heliolinc3d-gpu pipeline "ppdb_*.parquet" -o run1 --link-args "--window-nights 14 --device gpu"

# main belt only, fast
heliolinc3d-gpu link det.parquet -o mba.parquet --r-min 1.8 --r-max 4 --n-r 12 --rdot-max 0.006 --n-rdot 5

# NEO-focused, faster tracklets allowed, strict output
heliolinc3d-gpu link det.parquet -o neo.parquet --r-min 0.8 --r-max 2 --n-r 16 --rdot-max 0.02 --n-rdot 11 \
    --ratemax-deg 10 --chi2-max 10

# Earth + L2, pairs across stations
heliolinc3d-gpu link det.parquet --cross-station --max-baseline 0.011 --rho-floor 0.5

# a survey season in rolling 14-night windows, one arc per object
heliolinc3d-gpu link season.parquet -o season.parquet --window-nights 14 --step-nights 1 --workers 16 --chi2-max 100
```
