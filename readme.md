# california-nfi

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21632654.svg)](https://doi.org/10.5281/zenodo.21632654)

This repository holds the codes (and some of the data) required for reproducing the results of the 2026 California nFI paper (submitted to JGR: Solid Earth). See [py-nfi](https://github.com/ivandevert/py-nfi) for details on the normalized frequency index method and installation.

## Repository layout
```
california-nfi/
├── catalogs/               # Earthquake and station catalogs are saved here
├── comparison_datasets/    # External datasets used to compare to nFI results
├── lib/                    # Shared helper modules imported by the scripts
├── notebooks/
│   └── paper_figures.ipynb # Produces (most of) the figures in the paper
├── results/
│   └── run_27/             # Final nFI results used in the paper, see notes below
├── scripts/                # Workflow and analysis scripts
│   ├── data_processing/    # Catalog and waveform preparation, see notes below
│   │   ├── download_eq_catalogs.py
│   │   ├── get_station_catalog.py
│   │   ├── get_aws_waveforms.py
│   │   ├── get_aws_phase.py
│   │   ├── compute_spectra.py
│   │   └── correct_gain_changes.py
│   └── run_nfi/            # Holds scripts for runs of computing nFI
│       ├── compute_nfi.py     # Template for computing nFI
│       ├── compute_nfi_27.py  # Settings used for run_27
│       └── compute_nfi_28.py  # Same settings as run_27, with recomputed spectra
├── config_TEMPLATE.yaml    # Template for config.yaml, which holds paths and settings
├── LICENSE
└── readme.md               # This file
```
Waveforms, phase picks, instrument responses, and spectra are too large to include here. They are created by the data processing scripts.

## Setup
1) Install [py-nfi](https://github.com/ivandevert/py-nfi). The scripts here also use `numpy`, `pandas`, `scipy`, `matplotlib`, `shapely`, `obspy`, `multitaper`, `boto3`, `requests`, `unlzw3`, `h5py`, `hdf5plugin`, `pyyaml`, and `tqdm`. The figures notebook additionally needs `geopandas`, `cartopy`, `pygmt`, `xarray`, and `scikit-learn`.
2) Copy `config_TEMPLATE.yaml` to `config.yaml` in the same folder, and set `project_dir` and `storage_dir` to the path of this repository. `storage_dir` can point to a different volume with more space for raw waveforms.

## Data processing scripts
Each of the scripts in the `scripts/data_processing/` folder downloads, cleans, processes, and saves part of the required dataset:

### download_eq_catalogs.py
This script does the following:
- Downloads earthquake catalogs from NCEDC and SCEDC servers and saves in a consistent format
- Relocates events based on two relocated catalogs: [Hauksson et al. (2012)](https://scedc.caltech.edu/data/alt-2011-dd-hauksson-yang-shearer.html) for southern California, and [Waldhauser and Schaff (2008)](https://nocaldd.ldeo.columbia.edu/) for northern California. The version used for northern California ends in December 2021
- Flags SCEDC earthquakes outside of, and NCEDC earthquakes inside, a hand-drawn polygon in southern California, approximately separating the natural break in norcal and socal seismicity. Flagged events are kept in the catalog, in the `wrong_network` column
- Saves the cleaned, combined catalog as `catalogs/event_catalog.csv`

---

**event_catalog.csv** column description:
1) **event_name**: unique event identifier (string). Format is `{source}{event_id}`, where `event_id` is the event ID or event name reported by either the NCEDC or SCEDC, and `source` is `n` for NCEDC events and `s` for SCEDC events
2) **edatetime**: UTC origin time (string). Format is `YYYY-MM-DD HH:MM:SS.SSS`
3) **emag**: event catalog magnitude (float). Reported by source network.
4) **emagtype**: magnitude type reported by the source network (string), e.g. `ml`, `mw`, `md` (among others)
5) **elat**: event latitude in decimal degrees (float).
6) **elon**: event longitude in decimal degrees (float).
7) **edep**: event depth in kilometers (float). Positive is below geoid height.
8) **nst**: number of stations (or phase picks) used in the event location (integer)
9) **etype**: event type (string), e.g. `eq` for earthquake. Assigned by source network.
10) **relocated**: whether the event location was replaced with a relocated catalog position (integer), `1` if origin is relocated, `0` if the original network location was retained.

---

**non_eq_catalog.csv** lists only the events that are not ordinary earthquakes, mainly quarry blasts (`qb`), long-period volcanic events (`lp`), and explosions (`ex`), with the same columns. It is provided for reference, and is not made or used by the scripts here.

---

### get_station_catalog.py
This script:
- Downloads station metadata from NCEDC and SCEDC, and response information from NCEDC, SCEDC, and EarthScope
- Cleans and saves **station** metadata to `catalogs/station_catalog.csv`
- Cleans and saves **channel** metadata to `catalogs/channel_catalog.csv`. Station location information is redundant to that in `station_catalog.csv`, but this file is created for convenience.
- Saves `catalogs/channel_epoch_catalog.csv`, which lists the separate time periods (epochs) of each channel
- Saves response information in `catalogs/response/xml/`, one StationXML file per station

---

**station_catalog.csv** column description:

This file is pipe-delimited (`|`), with a one-line provenance header above the
column names (hence `skiprows=1` when reading it).

1) **station_name**: station identifier (string). Format is `{network}.{station}`, e.g. `CI.CCA`
2) **slat**: station latitude in decimal degrees (float).
3) **slon**: station longitude in decimal degrees (float).
4) **sele**: station elevation in meters (float). Positive is above geoid height.
5) **sdep**: emplacement depth of the sensor below the surface in meters (float). Mostly unused in these codes, but retained.
6) **source**: data center the station metadata was retrieved from (string), e.g. `ncedc` or `scedc`. 

---

**channel_catalog.csv** column description:

Also pipe-delimited (`|`) with a one-line provenance header (`skiprows=1`). One
row per channel; the station-level columns (`slat`, `slon`, `sele`, `sdep`,
`source`) repeat the values from `station_catalog.csv` for the parent station.

1) **channel_name**: channel identifier (string). Format is `{network}.{station}.{location}.{channel}`, e.g. `CI.CCA..HHZ`
2) **station_name**: parent station identifier (string), `{network}.{station}`. Joins to `station_catalog.csv`
3) **slat**: station latitude in decimal degrees (float).
4) **slon**: station longitude in decimal degrees (float).
5) **sele**: station elevation in meters (float). Positive is above geoid height.
6) **sdep**: emplacement depth of the sensor below the surface in meters (float). Mostly unused in these codes, but retained.
7) **sazi**: channel azimuth in degrees (float).
8) **sdip**: channel dip in degrees (float). 
9) **sample_rate**: channel sampling rate in samples per second (float).
10) **units**: physical units of the instrument-corrected data (string), e.g. `m/s` for a velocity sensor.
11) **scale**: overall sensitivity relating raw counts to `units` at frequency `scalefreq` (float).
12) **scalefreq**: frequency in Hz at which `scale` is defined (float).
13) **source**: data center the channel metadata was retrieved from (string), e.g. `ncedc` or `scedc`.

**Note:** station_name has the format `NET.STA`. This uniquely identifies the *station*; there may be multiple channels recording here but they are all assumed to have the same latitude, longitude, and elevation. 

---

### get_aws_waveforms.py
This script:
- Loads event and station information
- Downloads event-based miniSEED waveforms from the public AWS buckets hosted by [NCEDC](https://ncedc.org/db/cloud.html) (`ncedc-pds`) and [SCEDC](https://scedc.caltech.edu/data/cloud.html) (`scedc-pds`); no AWS credentials are required
- Cleans each downloaded stream: removes traces with large station-epicentral distances, removes non-seismometer channels and unexpected sampling rates, and trims waveforms to a window around the origin time
- Saves cleaned waveforms to `waveforms/{year}/{julian_day}/{event_name}/{event_name}_{ncedc|scedc}.ms`. One miniseed file per event.
- Tracks per-event download status in `waveforms/dataset_status.csv`, so the script can be safely interrupted and re-run to resume where it left off
- Produces a validation figure (`figures/aws_data_ratio_by_source.png`) showing the daily fraction of events with downloaded data, alongside event magnitudes, for the full catalog and for each data center separately

---

### get_aws_phase.py
This script downloads P- and S-wave phase-arrival picks for the events in the
earthquake catalog from the NCEDC (`ncedc-pds`) and SCEDC (`scedc-pds`) public
AWS buckets; no AWS credentials are required. It parses each network's format,
merges the two sources, and writes consolidated monthly pick files to
`catalogs/phase/combined/{year}.{month}.mphase`.

**.mphase file format:** JSON object mapping `event_name` to a 5-element list:
`[origin_time, station_names, phases, picks, qualities]`, where `station_names`,
`phases` (`"P"`/`"S"`), `picks` (travel time in seconds), and `qualities` are
parallel lists, one entry per pick. Floats are rounded to 2 decimals on write.

---

### compute_spectra.py
This script computes signal and noise spectra for every vertical-component waveform
with a P pick. For each event it loads the cleaned miniSEED (from `get_aws_waveforms.py`)
and phase picks (from `get_aws_phase.py`), selects a P-phase signal window and a
preceding noise window of equal length (the window length scales with event
magnitude), computes a multitaper power spectrum for each, removes the instrument
response, and resamples to a common frequency grid. Parameters are in the
`compute_spectra` section of `config.yaml`.

**Output:** `spectra/records.h5`, sorted by event time, with one row per station-channel record:
- `s2` — signal spectra, shape `(nrecords, nf)`, float32
- `s1` — noise spectra, shape `(nrecords, nf)`, float32
- `x2` — signal-window waveforms (counts), padded with NaN; `x2_nt` is the true number of samples
- `event_names` — event identifier (bytes)
- `channel_names` — `NET.STA.LOC.CHA` (bytes)
- `deldist` — station-epicentral distance in km, float32
- `f` — frequencies (Hz): `nf` = 76 points linearly spaced from 0 to the Nyquist frequency of 50 Hz

To load the spectra, use `load_spectra()` in `lib/helper_functions.py`.

The script skips events already listed in `spectra/records.h5.log`. To recompute
everything, move or rename both files first.

### correct_gain_changes.py
This script detects undocumented gain changes from steps in each channel's noise level,
and corrects the spectra for them. It writes `s1.npy`, `s2.npy`, `event_names.npy`,
`channel_names.npy`, and `deldist.npy` to `spectra/gain_corrected/`. Set
`dry_run = False` in the script to save the output. To use the uncorrected spectra
instead, set `use_gain_corrected = False` in the nFI script.

---

## nFI results
The final results are in `results/run_27/`. This run uses station distances of
10-100 km, and excludes stations where more than 25% of records have
log-beta >= 0.

- `logbeta.txt` — output of `compute_nfi_27.py`, one row per event, whitespace-delimited
- `logbeta_filtered.txt` — same columns, after removing any events outside the region of their source network (made by `paper_figures.ipynb`)
- `nfi_all.csv` — `logbeta_filtered.txt` as a CSV, without quarry blasts and explosions
- `nfi_large.csv` — `nfi_all.csv` for M >= 2.0 only
- `excluded_logbeta_pos.csv` — the 83 excluded stations, with their number of records (`nrec`) and proportion of records with log-beta >= 0 (`prop_pos`)
- `params.logbeta` — parameters passed to py-nfi (Python pickle)

---

**logbeta.txt** column description:
1) **event_name**, **edatetime**, **etype**, **emag**, **elon**, **elat**, **edep**: same as in `event_catalog.csv`
2) **nrec**: number of station-channel records used for the event (integer)
3) **dlogbeta**: event log-beta relative to nearby calibration events, before the magnitude correction (float)
4) **dlogbeta_std**: uncertainty (standard deviation) of `dlogbeta` (float)
5) **dlogbeta_lower**, **dlogbeta_upper**: bounds of the 95% confidence interval of `dlogbeta` (float)
6) **nfi**: normalized frequency index, i.e. `dlogbeta` after the magnitude correction (float)

The CSV files have an additional unnamed index column and **source**, the source network (`n` for NCEDC, `s` for SCEDC). See [py-nfi](https://github.com/ivandevert/py-nfi) for details on how these values are computed.


## Reproducing results of the 2026 California nFI paper (submitted to JGR: Solid Earth)

To use the published nFI values, no processing is needed: see **nFI results** above.

To recompute them from the raw data, follow **Setup**, then run the following in order.
See **Data processing scripts** above for details and output formats.

1) `scripts/data_processing/download_eq_catalogs.py` — build the earthquake catalog
   → `catalogs/event_catalog.csv`. This overwrites the catalog in this repository; skip it to use the catalog from the paper
2) `scripts/data_processing/get_station_catalog.py` — download station/channel metadata and responses
   → `catalogs/station_catalog.csv`, `catalogs/channel_catalog.csv`, `catalogs/channel_epoch_catalog.csv`, `catalogs/response/xml/`
3) `scripts/data_processing/get_aws_waveforms.py` — download and clean event waveforms
   → `waveforms/{year}/{jday}/{event_name}/`
4) `scripts/data_processing/get_aws_phase.py` — download and merge phase picks
   → `catalogs/phase/combined/{year}.{month}.mphase`
5) `scripts/data_processing/compute_spectra.py` — compute signal/noise spectra
   → `spectra/records.h5`
6) `scripts/data_processing/correct_gain_changes.py` — correct undocumented gain changes (set `dry_run = False`)
   → `spectra/gain_corrected/`
7) `scripts/run_nfi/compute_nfi_28.py` — compute nFI and uncertainties, with the run_27 settings
   → `results/run_28/`. Values will differ from run_27, which used spectra that were missing records from many stations with S picks
8) `notebooks/paper_figures.ipynb` — make the figures
   → `figures/{run_name}/`

For other settings or datasets, start from `scripts/run_nfi/compute_nfi.py`.

Some comparison datasets that `paper_figures.ipynb` reads are not included in this repository, including the [USGS Quaternary faults database](https://www.usgs.gov/programs/earthquake-hazards/faults) (`comparison_datasets/qfaults/`) and the focal mechanism catalog (`comparison_datasets/focal_meca_cheng2026/`). Get these from their original sources.
