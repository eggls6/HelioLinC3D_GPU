# Command line

Installing the package provides the `heliolinc3d-gpu` command with three subcommands. The help text below is from version 0.2.5.

## heliolinc3d-gpu simulate

```text
usage: heliolinc3d-gpu simulate [-h] [--n-mba N_MBA] [--n-neo N_NEO] [--stations {1,2}]
                                [--false-per-visit FALSE_PER_VISIT] [--field-deg FIELD_DEG]
                                [--seed SEED]
                                output

positional arguments:
  output                CSV file to write

options:
  -h, --help            show this help message and exit
  --n-mba N_MBA         main-belt objects (default: 200)
  --n-neo N_NEO         near-Earth objects (default: 20)
  --stations {1,2}      1: Earth; 2: Earth + L2-like (default: 1)
  --false-per-visit FALSE_PER_VISIT
                        false detections per visit (default: 200)
  --field-deg FIELD_DEG
                        field half-width [deg] (default: 8.0)
  --seed SEED           random seed (default: 1)
```

## heliolinc3d-gpu link

```text
usage: heliolinc3d-gpu link [-h] [-o OUTPUT] [--r-min R_MIN] [--r-max R_MAX] [--n-r N_R]
                            [--rdot-max RDOT_MAX] [--n-rdot N_RDOT] [--roots {1,-1} [{1,-1} ...]]
                            [--tref TREF] [--no-light-time] [--sc-iter SC_ITER] [--dtmin DTMIN]
                            [--dtmax DTMAX] [--ratemax-deg RATEMAX_DEG]
                            [--ratemin-deg RATEMIN_DEG] [--cross-station]
                            [--max-baseline MAX_BASELINE] [--rho-floor RHO_FLOOR] [--cr CR]
                            [--fixed-radius] [--tscale TSCALE] [--min-samples MIN_SAMPLES]
                            [--min-nights MIN_NIGHTS] [--trim TRIM] [--var-limit VAR_LIMIT]
                            [--chi2-iters CHI2_ITERS] [--chi2-max CHI2_MAX]
                            [--window-nights WINDOW_NIGHTS] [--step-nights STEP_NIGHTS]
                            [--merge {union,subset,exact,none}] [--merge-chi2 MERGE_CHI2]
                            [--device {auto,gpu,cpu}] [--workers WORKERS] [-v]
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
  --cross-station       also pair detections of different stations
  --max-baseline MAX_BASELINE
                        max station separation [au]
  --rho-floor RHO_FLOOR
                        closest range [au] for the cross-station parallax widening; 0.05 if unset

clustering and filtering:
  --cr CR               clustering radius [au] at 1 au range (default: 0.002)
  --fixed-radius        do not scale the radius with range
  --tscale TSCALE       velocity scale [day]; a quarter of the window if unset
  --min-samples MIN_SAMPLES
                        DBSCAN min_samples (default: 3)
  --min-nights MIN_NIGHTS
                        minimum distinct nights per linkage (default: 3)
  --trim TRIM           tail fraction trimmed from the mean state (default: 0.25)
  --var-limit VAR_LIMIT
                        max cluster position spread [au^2]; no limit if unset
  --chi2-iters CHI2_ITERS
                        maximum Levenberg-Marquardt iterations (default: 100)
  --chi2-max CHI2_MAX   keep linkages with chi2_red below this; keep all if unset

rolling windows:
  --window-nights WINDOW_NIGHTS
                        link in rolling windows of this many nights; one window over all data if
                        unset
  --step-nights STEP_NIGHTS
                        shift between rolling windows [nights] (default: 1)
  --merge {union,subset,exact,none}
                        combine windows: join overlapping linkages into refitted arcs (union),
                        drop contained subsets (subset), drop repeated sets (exact), or keep all
                        (default: union)
  --merge-chi2 MERGE_CHI2
                        merging only among linkages below this chi2_red; joined arcs must also fit
                        below it (default: 10.0)

execution:
  --device {auto,gpu,cpu}
                        array backend (default: auto)
  --workers WORKERS     CPU processes: over hypotheses, or over windows when rolling (ignored on
                        GPU) (default: 1)
  -v, --verbose         progress output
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

## Examples

```bash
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
