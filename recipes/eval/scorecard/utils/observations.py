# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Station observations as scorecard truth.

The truth is GHCNh, NOAA's hourly station archive, read through
:class:`earth2studio.data.GHCNHourly`. Each station keeps the report nearest
every full hour, within 30 minutes, and the hourly values sit in a zarr store
on the stations' point grid. A campaign interpolates its forecast onto the
same points with ``output.regrid`` and reads the store back with
:class:`StationObservations`, so the recipe scores station reports like any
gridded truth::

    output:
      regrid:
        grid:
          _target_: scorecard.utils.observations.station_grid
          path: cfg/stations/ghcnh_2025.csv
        method: bilinear
    verification_source:
      _target_: scorecard.utils.observations.StationObservations
      store_path: <store>

Two commands build the inputs, run from the recipe root::

    # the station list: WMO stations with t2m at 90% of the synoptic hours,
    # without stations full of gross wind reports
    python -m scorecard.utils.observations stations --year 2025 \\
        --out scorecard/cfg/stations/ghcnh_2025.csv --work <dir>
    # the hourly store of those stations
    python -m scorecard.utils.observations store \\
        --stations scorecard/cfg/stations/ghcnh_2025.csv \\
        --start 2025-01-01T00:00 --end 2026-01-06T00:00 \\
        --out <dir>/ghcnh_2025.zarr --work <dir>

Set ``EARTH2STUDIO_CACHE`` to put the downloaded station files somewhere
with room: the 2025 candidates take a few tens of GB.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from src.data import PredownloadedSource

from earth2studio.grids import PointGrid

# Scorecard root: relative station-list paths resolve against it.
SCORECARD = Path(__file__).resolve().parents[1]

VARIABLES = ("t2m", "u10m", "v10m")
TOLERANCE = np.timedelta64(30, "m")
# GHCNh carries quality codes that GHCNHourly does not read, so the store
# drops reports outside these bounds, which sit just beyond the observed
# records. They are the only quality control.
T2M_RANGE = (180.0, 335.0)  # K
MAX_WIND = 50.0  # m s-1, 10 m wind speed
# The station list keeps stations with t2m at MIN_AVAILABILITY of the
# 00/06/12/18 UTC hours, one per cell of CELL_DEGREES. It leaves out a station
# whose wind exceeds GROSS_WIND in more than MAX_GROSS_SHARE of its reports.
# In 2025 that removed stations in Antarctica, Chile and the Falkland Islands,
# one of them with a quarter of its reports above 35 m s-1.
MIN_AVAILABILITY = 0.9
CELL_DEGREES = 0.25
GROSS_WIND = 30.0  # m s-1
MAX_GROSS_SHARE = 0.01


def read_stations(path: str | os.PathLike) -> pd.DataFrame:
    """Read a station list written by the ``stations`` command.

    Parameters
    ----------
    path : str | os.PathLike
        CSV path: absolute, relative to the working directory, or relative to
        the scorecard directory (as campaigns give it).

    Returns
    -------
    pd.DataFrame
        One row per station in point-grid order, with ``station``, ``wmo``,
        ``lat`` and ``lon`` (degrees east, as GHCNh lists it) and ``elev``.
    """
    path = Path(path)
    if not path.is_absolute() and not path.is_file():
        path = SCORECARD / path
    table = pd.read_csv(path, dtype={"station": str, "wmo": str})
    missing = {"station", "lat", "lon"} - set(table.columns)
    if missing:
        raise ValueError(f"Station list {path} lacks columns {sorted(missing)}")
    return table


def station_grid(path: str | os.PathLike) -> PointGrid:
    """The point grid of a station list, longitudes on [0, 360).

    Parameters
    ----------
    path : str | os.PathLike
        CSV path, as :func:`read_stations` takes it.

    Returns
    -------
    PointGrid
        Stations along ``x`` in list order.
    """
    table = read_stations(path)
    return PointGrid(
        table["lat"].to_numpy(np.float64),
        np.mod(table["lon"].to_numpy(np.float64), 360.0),
    )


class StationObservations(PredownloadedSource):
    """Hourly station reports on their point grid, read as verification.

    The store holds one array per variable on ``(time, x)`` with each
    station's ``lat`` and ``lon`` along ``x``, as the ``store`` command of
    this module writes it. A station without a report within 30 minutes of
    an hour holds NaN there; with ``scoring.nan_policy: mask`` online scoring
    leaves it out of that step.

    Parameters
    ----------
    store_path : str
        Path to the zarr store.
    """

    def __init__(self, store_path: str) -> None:
        super().__init__(store_path)
        coords = self._da.coords
        if not ("lat" in coords and "lon" in coords and coords["lat"].dims == ("x",)):
            raise ValueError(
                f"'{store_path}' is not a station store: it needs lat and lon along x"
            )


def nearest_reports(
    times: np.ndarray,
    values: np.ndarray,
    targets: np.ndarray,
    tolerance: np.timedelta64 = TOLERANCE,
) -> np.ndarray:
    """Value of the report nearest each target time.

    Parameters
    ----------
    times : np.ndarray
        Report times (``datetime64``), in any order.
    values : np.ndarray
        Report values, aligned with ``times``.
    targets : np.ndarray
        Times to sample (``datetime64``), sorted.
    tolerance : np.timedelta64, optional
        Largest distance to a report, by default 30 minutes

    Returns
    -------
    np.ndarray
        float32 values at ``targets``, NaN with no report within the
        tolerance. Of two reports equally close, the earlier one wins.
    """
    out = np.full(targets.shape, np.nan, dtype=np.float32)
    keep = np.isfinite(values)
    times = np.asarray(times, dtype="datetime64[ns]")[keep]
    values = np.asarray(values, dtype=np.float64)[keep]
    if times.size == 0:
        return out
    order = np.argsort(times, kind="stable")
    times, values = times[order], values[order]
    targets = np.asarray(targets, dtype="datetime64[ns]")
    after = np.searchsorted(times, targets)
    left = np.clip(after - 1, 0, times.size - 1)
    right = np.clip(after, 0, times.size - 1)
    to_left = np.abs(targets - times[left])
    to_right = np.abs(times[right] - targets)
    pick = np.where(to_right < to_left, right, left)
    near = np.minimum(to_left, to_right) <= tolerance
    out[near] = values[pick[near]]
    return out


def quality_control(values: np.ndarray) -> np.ndarray:
    """Drop reports outside the physical bounds, in place.

    Parameters
    ----------
    values : np.ndarray
        ``[station, time, variable]`` array in :data:`VARIABLES` order.

    Returns
    -------
    np.ndarray
        The same array. A 2 m temperature outside :data:`T2M_RANGE` becomes
        NaN, and so do both wind components of a report whose speed exceeds
        :data:`MAX_WIND` or that carries only one of them.
    """
    t2m, u, v = (VARIABLES.index(n) for n in ("t2m", "u10m", "v10m"))
    temperature = values[..., t2m]
    with np.errstate(invalid="ignore"):
        temperature[(temperature < T2M_RANGE[0]) | (temperature > T2M_RANGE[1])] = (
            np.nan
        )
        speed = np.hypot(values[..., u], values[..., v])
        bad = ~(speed <= MAX_WIND)
    values[..., u][bad] = np.nan
    values[..., v][bad] = np.nan
    return values


def hourly_values(
    frame: pd.DataFrame,
    stations: Sequence[str],
    hours: np.ndarray,
    tolerance: np.timedelta64 = TOLERANCE,
) -> np.ndarray:
    """Reduce a long GHCNh frame to one value per station, hour and variable.

    Parameters
    ----------
    frame : pd.DataFrame
        :class:`~earth2studio.data.GHCNHourly` output: ``station``, ``time``,
        ``variable`` and ``observation`` columns.
    stations : Sequence[str]
        Stations in output order.
    hours : np.ndarray
        Target times (``datetime64``), sorted.
    tolerance : np.timedelta64, optional
        Largest distance to a report, by default 30 minutes

    Returns
    -------
    np.ndarray
        float32 ``[station, time, variable]`` in :data:`VARIABLES` order,
        quality controlled.
    """
    out = np.full((len(stations), hours.size, len(VARIABLES)), np.nan, np.float32)
    if frame.empty:
        return out
    row = {s: i for i, s in enumerate(stations)}
    col = {v: j for j, v in enumerate(VARIABLES)}
    frame = frame[frame["variable"].isin(VARIABLES) & frame["station"].isin(row)]
    for (station, variable), group in frame.groupby(["station", "variable"]):
        out[row[station], :, col[variable]] = nearest_reports(
            group["time"].to_numpy(),
            group["observation"].to_numpy(),
            hours,
            tolerance,
        )
    return quality_control(out)


def _fetch_chunk(task: tuple) -> np.ndarray:
    """Download one chunk of stations and reduce it to hourly values."""
    from earth2studio.data import GHCNHourly

    stations, hours, workers, path = task
    if path is not None and os.path.isfile(path):
        return np.load(path)["values"]
    start = pd.Timestamp(hours[0]).to_pydatetime()
    # The window opens at the first hour: GHCNh files cover a calendar year,
    # and an earlier start would download the previous year for a half hour.
    span = np.timedelta64(hours[-1] - hours[0], "ns") + TOLERANCE
    source = GHCNHourly(
        list(stations),
        time_tolerance=(np.timedelta64(0, "m"), span),
        cache=True,
        verbose=False,
        async_workers=workers,
    )
    frame = source([start], list(VARIABLES))
    values = hourly_values(frame, stations, hours)
    if path is not None:
        np.savez(path, values=values)
    return values


def fetch_hourly(
    stations: Sequence[str],
    hours: np.ndarray,
    work: str | os.PathLike | None = None,
    chunk: int = 100,
    processes: int = 4,
    workers: int = 16,
) -> np.ndarray:
    """Hourly values of many stations, fetched in parallel chunks.

    Parameters
    ----------
    stations : Sequence[str]
        GHCNh station IDs.
    hours : np.ndarray
        Target times (``datetime64``), sorted.
    work : str | os.PathLike | None, optional
        Directory keeping each finished chunk, so a rerun resumes, by default
        None
    chunk : int, optional
        Stations per chunk, by default 100
    processes : int, optional
        Chunks in flight, by default 4
    workers : int, optional
        Concurrent downloads per chunk, by default 16

    Returns
    -------
    np.ndarray
        float32 ``[station, time, variable]``.
    """
    stations = list(stations)
    tag = hashlib.sha256(
        (",".join(stations) + str(hours[0]) + str(hours[-1])).encode()
    ).hexdigest()[:12]
    if work is not None:
        Path(work, tag).mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            stations[i : i + chunk],
            hours,
            workers,
            (
                None
                if work is None
                else str(Path(work, tag, f"chunk_{i // chunk:05d}.npz"))
            ),
        )
        for i in range(0, len(stations), chunk)
    ]
    # Spawned workers: obstore's async runtime, started in this process when
    # it read the station list, does not survive a fork, and a forked
    # worker's downloads then hang until the source's timeout.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=processes, mp_context=context) as pool:
        parts = []
        for k, part in enumerate(pool.map(_fetch_chunk, tasks)):
            parts.append(part)
            print(
                f"chunk {k + 1}/{len(tasks)}: {len(tasks[k][0])} stations", flush=True
            )
    return np.concatenate(parts, axis=0)


def availability(values: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Share of the 00/06/12/18 UTC hours with a value, per station and variable.

    Parameters
    ----------
    values : np.ndarray
        ``[station, time, variable]`` array.
    hours : np.ndarray
        Its times (``datetime64``).

    Returns
    -------
    np.ndarray
        ``[station, variable]`` fractions.
    """
    synoptic = pd.DatetimeIndex(hours).hour.isin((0, 6, 12, 18))
    return np.isfinite(values[:, synoptic, :]).mean(axis=1)


def gross_wind_share(values: np.ndarray) -> np.ndarray:
    """Share of each station's wind reports faster than :data:`GROSS_WIND`.

    Parameters
    ----------
    values : np.ndarray
        ``[station, time, variable]`` array in :data:`VARIABLES` order.

    Returns
    -------
    np.ndarray
        One fraction per station, 0 without wind reports.
    """
    u, v = VARIABLES.index("u10m"), VARIABLES.index("v10m")
    speed = np.hypot(values[..., u], values[..., v])
    reports = np.isfinite(speed).sum(axis=1)
    with np.errstate(invalid="ignore"):
        fast = (speed > GROSS_WIND).sum(axis=1)
    return fast / np.maximum(reports, 1)


def select_stations(
    table: pd.DataFrame,
    share: np.ndarray,
    gross: np.ndarray | None = None,
    min_availability: float = MIN_AVAILABILITY,
    cell_degrees: float = CELL_DEGREES,
) -> pd.DataFrame:
    """Keep the stations reporting t2m often enough, one per grid cell.

    Parameters
    ----------
    table : pd.DataFrame
        Candidates with ``station``, ``lat`` and ``lon``, aligned with
        ``share``.
    share : np.ndarray
        ``[station, variable]`` availability from :func:`availability`.
    gross : np.ndarray | None, optional
        Per-station share of gross wind reports from
        :func:`gross_wind_share`; the selection drops stations above
        :data:`MAX_GROSS_SHARE` before thinning, by default None
    min_availability : float, optional
        Least t2m availability, by default 0.9
    cell_degrees : float, optional
        Cell size for thinning: in a cell, the station with the highest t2m
        availability stays (the lower ID on a tie), by default 0.25

    Returns
    -------
    pd.DataFrame
        Kept stations sorted by ID, with ``t2m_availability`` and
        ``wind_availability`` columns.
    """
    table = table.reset_index(drop=True).copy()
    table["t2m_availability"] = share[:, VARIABLES.index("t2m")].round(4)
    table["wind_availability"] = share[:, VARIABLES.index("u10m")].round(4)
    keep = table["t2m_availability"] >= min_availability
    if gross is not None:
        keep &= np.asarray(gross) <= MAX_GROSS_SHARE
    table = table[keep]
    row = np.floor((table["lat"].to_numpy(float) + 90.0) / cell_degrees)
    col = np.floor(np.mod(table["lon"].to_numpy(float), 360.0) / cell_degrees)
    table = table.assign(_cell=row * 10_000 + col)
    table = table.sort_values(
        ["_cell", "t2m_availability", "station"], ascending=[True, False, True]
    )
    table = table.drop_duplicates("_cell").drop(columns="_cell")
    return table.sort_values("station").reset_index(drop=True)


def hourly_axis(start: str, end: str) -> np.ndarray:
    """Every full hour from ``start`` to ``end``, both included."""
    return np.arange(
        np.datetime64(start, "h"),
        np.datetime64(end, "h") + np.timedelta64(1, "h"),
        np.timedelta64(1, "h"),
    ).astype("datetime64[ns]")


def write_store(
    path: str | os.PathLike,
    table: pd.DataFrame,
    hours: np.ndarray,
    values: np.ndarray,
    attrs: dict | None = None,
) -> xr.Dataset:
    """Write hourly station values as a :class:`StationObservations` store.

    Parameters
    ----------
    path : str | os.PathLike
        Zarr store to create (replaced if present).
    table : pd.DataFrame
        The station list, in the order of ``values``.
    hours : np.ndarray
        Times of ``values``.
    values : np.ndarray
        float32 ``[station, time, variable]``.
    attrs : dict | None, optional
        Extra store attributes, by default None

    Returns
    -------
    xr.Dataset
        The dataset written.
    """
    grid = PointGrid(
        table["lat"].to_numpy(np.float64),
        np.mod(table["lon"].to_numpy(np.float64), 360.0),
    )
    ds = xr.Dataset(
        {
            name: (("time", "x"), np.ascontiguousarray(values[:, :, j].T))
            for j, name in enumerate(VARIABLES)
        },
        coords={
            "time": hours,
            "x": grid.x,
            "lat": ("x", grid.latitude),
            "lon": ("x", grid.longitude),
        },
        attrs={
            "source": "GHCNHourly",
            "stations": len(table),
            "tolerance_minutes": int(TOLERANCE / np.timedelta64(1, "m")),
            "t2m_range_K": list(T2M_RANGE),
            "max_wind_m_s": MAX_WIND,
            **(attrs or {}),
        },
    )
    encoding = {name: {"chunks": (24, len(table))} for name in VARIABLES}
    ds.to_zarr(str(path), mode="w", consolidated=False, encoding=encoding)
    return ds


def _candidates() -> pd.DataFrame:
    """GHCNh stations carrying a WMO identifier, as station-list rows."""
    from earth2studio.data import GHCNHourly

    meta = GHCNHourly.get_station_metadata()
    meta = meta[meta["WMO"].notna() & (meta["WMO"].str.strip() != "")]
    table = pd.DataFrame(
        {
            "station": meta["ID"].str.strip(),
            "wmo": meta["WMO"].str.strip(),
            "lat": pd.to_numeric(meta["LAT"], errors="coerce"),
            "lon": pd.to_numeric(meta["LON"], errors="coerce"),
            "elev": pd.to_numeric(meta["ELEV"], errors="coerce"),
        }
    )
    table = table.dropna(subset=["lat", "lon"])
    return table.drop_duplicates("station").sort_values("station")


def main(argv: Sequence[str] | None = None) -> int:
    """Build the station list or the hourly store (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("stations", "store"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--work", default=None, help="chunk directory for resuming")
        p.add_argument("--chunk", type=int, default=100)
        p.add_argument("--processes", type=int, default=4)
        p.add_argument("--workers", type=int, default=16)
    sub.choices["stations"].add_argument("--year", type=int, required=True)
    sub.choices["stations"].add_argument("--limit", type=int, default=None)
    sub.choices["store"].add_argument("--stations", required=True)
    sub.choices["store"].add_argument("--start", required=True)
    sub.choices["store"].add_argument("--end", required=True)
    args = ap.parse_args(argv)
    opts = {"chunk": args.chunk, "processes": args.processes, "workers": args.workers}

    if args.command == "stations":
        table = _candidates()
        if args.limit:
            table = table.head(args.limit)
        hours = hourly_axis(f"{args.year}-01-01T00", f"{args.year}-12-31T23")
        print(f"{len(table)} candidate stations, {hours.size} hours", flush=True)
        values = fetch_hourly(table["station"], hours, args.work, **opts)
        kept = select_stations(
            table, availability(values, hours), gross_wind_share(values)
        )
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        kept.to_csv(args.out, index=False, float_format="%.5f")
        print(f"kept {len(kept)} of {len(table)} stations -> {args.out}")
        return 0

    table = read_stations(args.stations)
    hours = hourly_axis(args.start, args.end)
    print(f"{len(table)} stations, {hours.size} hours", flush=True)
    values = fetch_hourly(table["station"], hours, args.work, **opts)
    write_store(
        args.out, table, hours, values, {"station_list": Path(args.stations).name}
    )
    share = np.isfinite(values).mean(axis=(0, 1))
    print(
        f"wrote {args.out}: "
        + ", ".join(f"{v} {s:.1%}" for v, s in zip(VARIABLES, share))
        + " of station-hours filled"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
