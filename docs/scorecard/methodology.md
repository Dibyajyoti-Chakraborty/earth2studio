# Scorecard methodology

This page covers what every scorecard shares. Each model page adds only what is
specific to that model.

## Campaign

The global models share one campaign:

- **Initial conditions**: 48 in 2025, four a month on days 1, 8, 15, and 22,
  at 00, 06, 12, and 18 UTC respectively.
- **Horizon**: 14 days, at the model's own time step.
- **Truth**: the ERA5 reanalysis from the ARCO archive.
- **Ensembles**: each probabilistic model runs its own ensemble size, listed on
  its page.

Regional models, such as StormCast, run event campaigns around named weather
events instead. Their pages list the events and their truth.

## Scoring

The recipe scores every grid point, weights it by the cosine of latitude, and
averages over the initial conditions. Regional models on a projected grid
weight every grid point the same. Each variable keeps its own units.

| Metric | What it measures | Units |
| --- | --- | --- |
| RMSE, MAE | error of a single forecast, one member for an ensemble | variable's |
| Bias | mean forecast minus truth, 0 for an unbiased model | variable's |
| Log spectral distance | error in the power spectrum, whole globe only | dB |
| RMSE (ensemble mean) | error of the ensemble mean | variable's |
| CRPS | error of the full ensemble distribution | variable's |
| Spread | square root of the mean ensemble variance | variable's |
| Spread / Skill | Spread over RMSE (ensemble mean), 1.0 for a calibrated ensemble | none |

Both RMSE curves and Spread take the square root after averaging over the
initial conditions, so they carry the variable's units. For RMSE, MAE, log
spectral distance, RMSE (ensemble mean), and CRPS, lower is better.
Deterministic models report the deterministic metrics only.

## Initializations

Forecasts start from ERA5 by default. Some models also have runs from other
analyses, and the plot's Initialization selector switches between them.

- **ERA5**: the default run. ERA5 gives both its initial conditions and its
  truth.
- **HealDA v2**: the same 2025 initial conditions, started from HealDA v2
  analyses. HealDA is an AI data assimilation model. A network on a HEALPix
  mesh turns a window of raw conventional and satellite observations from the
  NNJA archive into a global analysis. ERA5 stays the truth. Inputs that
  HealDA does not produce, such as six-hour precipitation, come from ERA5.
- **IFS**: a separate 2026 scorecard. The IFS HRES analyses of ECMWF open data
  give both its initial conditions and its truth, so the plot draws no ERA5 run
  beside it. Its baselines run on the same initial conditions and IFS truth.
  Its 17 initial conditions run every 54 hours from
  2026-10-20 12 UTC to 2026-11-25 12 UTC. From the 2026-10-20 06 UTC cycle on,
  the open data carries every input the models need except sea ice and
  sea-surface temperature. Those come from ERA5T and are not scored. The
  six-hour precipitation truth is the 0 to 6 h accumulation of the previous IFS
  cycle.

The plot opens the HealDA v2 and IFS runs on their 06 and 18 UTC initial
conditions. At these hours, HealDA v2 and ERA5 both use observations up to
3 hours after the initial time, which makes the comparison fair. At 00 and
12 UTC, ERA5 looks 9 hours ahead. The Init hour selector switches to all
hours or to one hour.

## Verification against observations

Some models also have runs scored against weather station reports instead of
an analysis. The plot's Verification selector switches between the two.

- **Stations**: 3,276 stations of the GHCN hourly archive of NOAA. Each
  carries a WMO identifier and reported 2 m temperature at 90% or more of the
  2025 hours at 00, 06, 12, and 18 UTC. Where two or more share a 0.25° cell,
  the one reporting most often stays. Stations with more than 1% of their
  wind reports above 30 m/s stay out. The
  [station list](https://github.com/NVIDIA/earth2studio/tree/main/recipes/eval/scorecard/cfg/stations)
  sits in the scorecard recipe.
- **Variables**: 2 m temperature and the two 10 m wind components. Fields
  without station reports, such as those on pressure levels, drop out of the
  plot's lists.
- **Matching**: each station keeps its report nearest every valid time,
  within 30 minutes. A station without one leaves that step. Bilinear
  interpolation brings the forecast to the station's position, with no
  correction for the height difference between the station and the model's
  terrain.
- **Quality control**: reports below 180 K or above 335 K, and winds above
  50 m/s, drop out. The quality codes of the archive stay unused.
- **Weighting**: every report counts the same. Dense networks, such as those
  of Europe and North America, carry most of the global average. The Region
  selector shows each area on its own.
- **Metrics**: the same as against ERA5, plus Bias, and without Spread /
  Skill. The error against a station includes observation and
  representativeness error, which the ensemble spread does not.

The analyses that start the forecasts assimilate reports from these stations,
so the scores of the first day are not independent of them.

## Reading the plot

Pick a metric, variable, and level, then hover for the exact value at each
lead time. The other selectors appear when a run has the data:

- **Initialization** and **Year**: switch between the runs above.
- **Verification**: the analysis truth or station observations, for runs
  that have both.
- **Region**: continental and latitude-band subsets of the globe.
- **Month**: initial conditions grouped by calendar month or by season (DJF,
  MAM, JJA, SON), drawn against the all-month curve. Inside the 06 and 18 UTC
  view, a month covers those initial conditions alone and stands on its own.
- **Init hour**: initial conditions grouped by synoptic cycle, or 06 and 18
  UTC together, drawn on their own.
- **Event**: skill during a named weather event, inside its time window and
  its region.
- **View**: the per-initial-condition heat map of RMSE or CRPS, instead of the
  curves averaged over initial conditions.
- **Baseline**: persistence and climatology reference forecasts, dashed. They
  appear for global models scored against ERA5, and for the IFS runs, scored
  against IFS analyses on the same initial conditions.

Only one of Region, Month, Init hour, and Event applies at a time, except a
month inside the 06 and 18 UTC view. Baselines always cover the whole grid and
all initial conditions.

## Data and reproducibility

The [Earth2Studio assets dataset](https://huggingface.co/datasets/nvidia/earth2studio-assets/tree/main/scorecard)
on Hugging Face holds the numbers behind every plot, in one folder for each
model and initialization. The
[scorecard recipe](https://github.com/NVIDIA/earth2studio/tree/main/recipes/eval/scorecard)
produces them and documents how to score another model. The
[evaluation recipe](https://github.com/NVIDIA/earth2studio/tree/main/recipes/eval)
runs the inference and the metrics. Each model page lists the run and
environment behind its numbers.
