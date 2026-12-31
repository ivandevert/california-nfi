# formerly compspec.ipynb
# Todo: update to use hdf5 instead of .mspec
# this is NOT IMPLEMENTED yet

# %%

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "BLOSC_NTHREADS", "BLOSC2_NTHREADS"):
    os.environ[_v] = "1"

NWORKERS = 8

# --- Built-in libraries --- #
import time
import json
from os import listdir
from os.path import join, isdir
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
from datetime import datetime, timezone

# --- Third-party libraries --- #
import numpy as np
import pandas as pd
from tqdm import trange, tqdm
import obspy
from obspy import read
import scipy
import scipy.signal as signal
import multitaper.utils as utils
from obspy import UTCDateTime as UTC
from obspy import read_inventory
import h5py
import hdf5plugin

# --- Load config --- #
import sys
from pathlib import Path

config_path = str(Path(__file__).resolve().parents[2] / "config.yaml")
lib_dir = str(Path(__file__).resolve().parents[2] / "lib")
sys.path.insert(0, lib_dir)
from helper_functions import load_config

cfg = load_config(config_path)
# --- End load config --- #

# %%
# # Program paths & parameters
cfg_paths = cfg["paths"]
cfg_params = cfg["compute_spectra"]

# Project directory
project_dir = cfg_paths["project_dir"]

# Directory for processing files (file lists, etc.)
proc_dir = join(project_dir, "proc/")

# Parent directory of waveforms. Individual event miniseed files are at:
#    <waveforms_dir>/<year>/<jday>/<event_name>_<method>.ms
waveforms_dir = cfg_paths["waveforms_dir"]

catalogs_dir = cfg_paths["catalogs_dir"]

# Parent directory of phase files. Monthly .miniphase files are at:
#    <phase_dir>/<full_source>/processed/<year>.<month>.miniphase
phase_dir = join(catalogs_dir, "phase/combined/")

# Directory holding station response .xml files
response_dir = join(catalogs_dir, "response/xml/")

# Path of the entire earthquake catalog
eq_catalog_path = cfg_paths["eq_catalog_filepath"]

# Might not need all these; check later
channel_catalog_path = join(catalogs_dir, "channel_catalog.csv")
station_catalog_path = join(catalogs_dir, "station_catalog.csv")

# HDF5 record store (replaces the .mspec tree + .npy aggregation)
h5_dir = join(project_dir, "spectra/")
h5_path = join(h5_dir, "records.h5")
h5_log_path = join(h5_dir, "records.h5.log")  # commit log: source of truth for resume

# Program parameters
t_buffer = cfg_params["t_buffer"]
t_window_desired = cfg_params["t_window_desired"]
sampling_rate = cfg_params["sampling_rate"]
phase = cfg_params["phase"]
allowed_components = cfg_params["allowed_components"]
allow_simple_correct = cfg_params["allow_simple_correct"]

dt = 1 / sampling_rate
nwin = int(t_window_desired * sampling_rate)
nf = int(nwin / 2 + 1)
f_nyquist = sampling_rate / 2
#


# Multitaper parameters
nw = cfg_params["nw"]
kspec = cfg_params["kspec"]
nfft = int(2 * t_window_desired * sampling_rate + 1)  # number of FFT points to pad to
iadapt = cfg_params["iadapt"]

# variable time window
min_twin = cfg_params["min_twin"]
max_twin = cfg_params["max_twin"]
d_twin = cfg_params["d_twin"]
M_min_twin = cfg_params["M_min_twin"]
M_max_twin = cfg_params["M_max_twin"]

# Padded width of x2 waveform rows (samples)
max_nt = int(round(max_twin * sampling_rate))

for d in [proc_dir, h5_dir]:
    if not isdir(d):
        os.makedirs(d)

# %%
# Number of time window lengths
ntwin = int((max_twin - min_twin) / d_twin + 1)
# Time window lengths
twins = np.linspace(min_twin, max_twin, ntwin)
nwins = (twins * sampling_rate).astype(int)
nffts = (2 * twins * sampling_rate + 1).astype(int)

# Guard: if d_twin does not evenly divide (max_twin - min_twin), the linspace
# spacing will not equal d_twin and get_time_window_length() will disagree
# with the precomputed taper set.
assert np.isclose(twins[1] - twins[0], d_twin), (
    f"d_twin={d_twin} does not evenly divide max_twin-min_twin="
    f"{max_twin - min_twin}; taper indexing would be inconsistent."
)

# Precompute slepian tapers
vn = [[]] * ntwin
lamb = [[]] * ntwin
for i in range(ntwin):
    vn[i], lamb[i] = utils.dpss(nwins[i], nw, kspec)

f_resample = np.linspace(0, f_nyquist, nf)


# %%
program_params = {
    "waveforms_dir": waveforms_dir,
    "min_twin": min_twin,
    "max_twin": max_twin,
    "d_twin": d_twin,
    "M_min_twin": M_min_twin,
    "M_max_twin": M_max_twin,
    "t_buffer": t_buffer,
    "t_window_desired": t_window_desired,
    "sampling_rate": sampling_rate,
    "nw": nw,
    "kspec": kspec,
    "nfft": nfft,
    "iadapt": iadapt,
    "nffts": nffts,
    "f_resample": f_resample,
    "vn": vn,
    "lamb": lamb,
    "allowed_components": allowed_components,
    "allow_simple_correct": allow_simple_correct,
    "max_nt": max_nt,
    "phase": phase,
}

# Only P is implemented downstream (pick matching is hardcoded to P)
assert phase == "P", "Only phase='P' is currently supported."

# %%
# Function definitions


# assign approximate p and s arrival times based on travel time tables
def mtspec_helper(x, nw, kspec, dt, nfft, iadapt, vn, lamb):
    # assumptions:
    # 1) x is real
    # 2) nfft is odd (nwin is even)

    npts = len(x)

    x = x[:, np.newaxis]

    nf = int((nfft + 1) / 2)
    f = scipy.fft.fftfreq(nfft, dt)
    df = f[1] - f[0]

    x = signal.detrend(x, axis=0, type="constant")
    xvar = np.var(x)

    yk, sk = utils.eigenspec(x, vn, lamb, nfft)

    spec, se, wt = utils.adaptspec(yk, sk, lamb, iadapt)
    sscal = np.sum(spec) * df
    sscal = xvar / sscal
    spec = sscal * spec

    freq = np.zeros((nf, 1), dtype=float)
    freq = f[0:nf]

    spec = spec[0:nf, 0]
    spec[0:nf] = 2.0 * spec[0:nf]
    spec[0] = 0.5 * spec[0]

    return freq, spec


# simplified variable time window length: assign time window lengths to
# each record based on emag. emag <=M_min_twin should have t_window = M_min_twin
# emag >= M_max_twin should have t_window = M_max_twin, emag between should be
# assigned a t_window between M_min_twin and M_max_twin
def get_time_window_length(emag, min_twin, max_twin, M_min_twin, M_max_twin, d_twin):
    ntwin = int((max_twin - min_twin) / d_twin + 1)
    if emag <= M_min_twin:
        return min_twin, 0
    elif emag >= M_max_twin:
        return max_twin, int(ntwin - 1)
    else:
        dMwin = (M_max_twin - M_min_twin) / (ntwin - 2)
        n = np.ceil((emag - M_min_twin) / dMwin)
        t_window = d_twin * n + min_twin
        return t_window, int(n)


def read_mphase(mphase_filepath):
    return json.load(open(mphase_filepath, "r"))


def load_picks_from_dir(phase_dir):
    """
    read all .mphase files in phase_dir and return a pick_dict:
    pick_dict[event_name] = [edatetime, [stnames], [phases], [picks], [qualities]]
    """

    phase_filepaths = [el for el in listdir(phase_dir) if el.endswith(".mphase")]
    phase_filepaths.sort()

    n_events_picked = 0
    n_picks = 0
    pick_dict = {}
    for f in tqdm(phase_filepaths, desc="Loading picks into memory"):
        D = read_mphase(join(phase_dir, f))
        pick_dict.update(D)
        n_events_picked += len(D)
        n_picks += sum([len(v[3]) for k, v in D.items()])
    print(
        f"Done. Picks for {len(pick_dict):,} events loaded from {len(phase_filepaths):,} .mphase files."
    )
    return pick_dict, n_events_picked, n_picks


def attach_distance_to_stream(st, elon, elat, station_locations_dict):
    for i, tr in enumerate(st):
        channel_name = tr.get_id()
        station_name = ".".join(channel_name.split(".")[:2])
        slon, slat, _ = station_locations_dict[station_name]
        dist = haversine_np(elon, elat, slon, slat)
        st[i].stats.distance = dist * 1e3

    return st


def haversine_np(lon1, lat1, lon2, lat2):
    """
    Calculate the great circle distance between two points
    on the earth (specified in decimal degrees)

    All args must be of equal length.
    tested: working
    """
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2

    c = 2 * np.arcsin(np.sqrt(a))
    km = 6378.137 * c
    return km


def get_station_id(trace_id):
    return ".".join(trace_id.split(".")[:2])


### Response functions
def build_response_lookup(xml_paths, eval_freqs):
    lookup = defaultdict(list)

    for path in tqdm(xml_paths):
        inv = read_inventory(path, format="STATIONXML")
        for net in inv:
            for sta in net:
                for cha in sta:
                    key = f"{net.code}.{sta.code}.{cha.location_code}.{cha.code}"
                    correction = get_correction(cha, eval_freqs)

                    if correction is None:
                        print(
                            f"{net.code}.{sta.code}.{cha.location_code}.{cha.code} {cha.start_date} to {cha.end_date}: Failed to get correction"
                        )
                    else:
                        lookup[key].append((cha.start_date, cha.end_date, correction))

    for key in lookup:
        
        # lookup[key].sort(key=lambda x: x[0]) # changed from this
        # None start dates (open-ended epochs) sort first
        lookup[key].sort(key=lambda x: (x[0] is not None, x[0]))

    return lookup


def get_correction(cha, eval_freqs):
    pi = 3.141592653589793
    resp = cha.response

    # Some channels have no response stages. Skip them unless they are HH
    if not resp.response_stages and not cha.code.startswith("HH"):
        return None
    elif not resp.response_stages and cha.code.startswith("HH"):
        # HH channels have mostly flat response in the band of interest
        sensitivity = resp.instrument_sensitivity
        if isinstance(sensitivity, obspy.core.inventory.response.InstrumentSensitivity):
            sensitivity = sensitivity.value
        correction = sensitivity * (2 * pi * eval_freqs)  # HH* are velocity
    else:
        # Otherwise, get the correction
        try:
            resp.recalculate_overall_sensitivity(10)
            correction = resp.get_evalresp_response_for_frequencies(
                eval_freqs, output="DISP", hide_sensitivity_mismatch_warning=True
            )
        except Exception as e:
            return None

    # convert from time-series correction to frequency-domain correction
    correction = np.abs(correction) ** 2

    return correction


def get_epoch_correction(key, event_time, response_lookup):
    corrections = response_lookup.get(key, [])

    if not corrections:
        return None

    for start, end, correction in corrections:
        # # FIX: end is None for currently operating (open-ended) channel
        # # epochs; comparing UTCDateTime < None raised TypeError and killed
        # # the whole event.
        # if start is not None and event_time < start:
        #     continue
        # if end is None or event_time < end:
        #     return correction

        if event_time >= start and event_time < end:
            return correction

    return None


# %%
# ---------------------------------------------------------------------------
# HDF5 record store: single-writer, append-only, crash-safe via commit log
# ---------------------------------------------------------------------------
STR_DT_EVENT = "S12"  # e.g. 'n73201047' -> 9 chars; 12 leaves headroom
STR_DT_CHAN = "S16"  # e.g. 'CI.WBM.00.HHZ' -> 13 chars

COMPRESSION = hdf5plugin.Blosc(
    cname="zstd", clevel=5, shuffle=hdf5plugin.Blosc.BITSHUFFLE
)

DATASETS = ["s1", "s2", "x2", "x2_nt", "deldist", "event_names", "channel_names"]


def create_records_store(path, nf, max_nt, f_resample, params, cfg_params):
    """Create records.h5 with empty resizable datasets + run metadata."""
    h5 = h5py.File(path, "w")

    def d2(name, ncol, dtype, chunk_rows):
        h5.create_dataset(
            name,
            shape=(0, ncol),
            maxshape=(None, ncol),
            dtype=dtype,
            chunks=(chunk_rows, ncol),
            **COMPRESSION,
        )

    def d1(name, dtype):
        h5.create_dataset(
            name,
            shape=(0,),
            maxshape=(None,),
            dtype=dtype,
            chunks=(65536,),
            **COMPRESSION,
        )

    d2("s1", nf, "f4", 2048)  # noise power spectra
    d2("s2", nf, "f4", 2048)  # signal power spectra
    d2("x2", max_nt, "f4", 256)  # signal waveforms, NaN-padded on the right
    d1("x2_nt", "i4")  # true (unpadded) sample count per row
    d1("deldist", "f4")
    d1("event_names", STR_DT_EVENT)
    d1("channel_names", STR_DT_CHAN)

    # Frequency axis stored once as its own dataset
    h5.create_dataset("f", data=f_resample.astype("f8"))

    # ---- Set run metadata as root attributes ----
    h5.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    h5.attrs["script"] = "compute_spectra.py"
    h5.attrs["description"] = (
        "Multitaper P-wave signal (s2) and pre-signal noise (s1) power "
        "spectra, response-corrected. x2 holds the "
        "raw signal-window waveform (counts), NaN-padded to max_nt; true "
        "length per row in x2_nt. Row order is completion order until the "
        "finalize step rewrites time-sorted (see attrs['time_sorted'])."
    )
    h5.attrs["x2_pad_value"] = "NaN"
    h5.attrs["time_sorted"] = False
    # Full parameter snapshot (tapers and f_resample excluded; f is stored
    # as a dataset above and the tapers are large & reproducible)
    param_snapshot = {
        k: v for k, v in params.items() if k not in ("vn", "lamb", "f_resample")
    }
    param_snapshot["nffts"] = [int(n) for n in params["nffts"]]
    h5.attrs["program_params_json"] = json.dumps(param_snapshot, default=str)
    h5.attrs["config_snapshot_json"] = json.dumps(cfg_params, default=str)
    h5.flush()
    return h5


def read_commit_log(log_path):
    """Return (processed_event_names:set, committed_rows:int)."""
    processed, committed_rows = set(), 0
    if os.path.exists(log_path):
        with open(log_path) as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line.startswith("#COMMIT"):
                    committed_rows = int(line.split()[1])
                elif line:
                    processed.add(line.split("\t")[0])
    return processed, committed_rows


def open_or_resume_store(path, log_path, nf, max_nt, f_resample, params, cfg_params):
    processed, committed_rows = read_commit_log(log_path)
    if os.path.exists(path) and processed:
        h5 = h5py.File(path, "a")
        # Roll back any rows that made it into the file but were never committed
        current = h5["s2"].shape[0]
        if current != committed_rows:
            print(
                f"Resume: truncating store from {current:,} to "
                f"{committed_rows:,} committed rows."
            )
            for name in DATASETS:
                h5[name].resize(committed_rows, axis=0)
            h5.flush()
        print(
            f"Resume: {len(processed):,} events already handled, "
            f"{committed_rows:,} rows in store."
        )
    else:
        # No usable log -> fresh store (overwrites any orphaned h5)
        h5 = create_records_store(path, nf, max_nt, f_resample, params, cfg_params)
        open(log_path, "w").close()
        processed = set()
    return h5, processed


class StoreWriter:
    """Buffers per-event payloads; appends + flushes + logs in blocks.

    Commit protocol (in order):
      1) resize datasets and write buffered rows
      2) h5.flush()  -> data is on disk
      3) append event names + '#COMMIT <total_rows>' to the log, fsync
    On resume, rows beyond the last #COMMIT are truncated and their events
    reprocessed, so a crash can never produce duplicate rows.
    """

    def __init__(self, h5, log_path, commit_every_rows=100_000):
        self.h5 = h5
        self.log = open(log_path, "a")
        self.commit_every_rows = commit_every_rows
        self._buf = {name: [] for name in DATASETS}
        self._buf_names = []  # (event_name, status) awaiting commit
        self._buf_rows = 0
        self.n_nan_dropped = 0

    def add(self, event_name, status, payload):
        """payload=None for failure statuses; still logged so resume skips them."""
        if payload is not None:
            s1, s2 = payload["s1"], payload["s2"]
            # NaN row filter (moved here from the old aggregation pass).
            # Note: x2 legitimately contains NaN padding; only spectra are
            # checked.
            bad = np.isnan(s1).any(axis=1) | np.isnan(s2).any(axis=1)
            if bad.any():
                self.n_nan_dropped += int(bad.sum())
                keep = ~bad
                for k in ("s1", "s2", "x2", "x2_nt", "deldist", "channel_names"):
                    payload[k] = payload[k][keep]
            n = len(payload["deldist"])
            if n == 0:
                status = "all_rows_nan"
            else:
                self._buf["s1"].append(payload["s1"])
                self._buf["s2"].append(payload["s2"])
                self._buf["x2"].append(payload["x2"])
                self._buf["x2_nt"].append(payload["x2_nt"])
                self._buf["deldist"].append(payload["deldist"])
                self._buf["event_names"].append(
                    np.full(n, event_name.encode(), dtype=STR_DT_EVENT)
                )
                self._buf["channel_names"].append(
                    payload["channel_names"].astype(STR_DT_CHAN)
                )
                self._buf_rows += n
        self._buf_names.append((event_name, status))
        if self._buf_rows >= self.commit_every_rows:
            self.commit()
        return status

    def commit(self):
        if self._buf_rows > 0:
            n0 = self.h5["s2"].shape[0]
            n1 = n0 + self._buf_rows
            for name in DATASETS:
                block = np.concatenate(self._buf[name], axis=0)
                self.h5[name].resize(n1, axis=0)
                self.h5[name][n0:n1] = block
                self._buf[name] = []
            self.h5.flush()  # data on disk BEFORE log lines
            total = n1
        else:
            total = self.h5["s2"].shape[0]
        for ename, status in self._buf_names:
            self.log.write(f"{ename}\t{status}\n")
        self.log.write(f"#COMMIT {total}\n")
        self.log.flush()
        os.fsync(self.log.fileno())
        self._buf_names = []
        self._buf_rows = 0

    def close(self, status_counts=None):
        self.commit()
        self.h5.attrs["n_records"] = self.h5["s2"].shape[0]
        self.h5.attrs["n_nan_rows_dropped"] = self.n_nan_dropped
        self.h5.attrs["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if status_counts is not None:
            self.h5.attrs["status_counts_json"] = json.dumps(status_counts)
            self.h5.attrs["n_events_with_records"] = status_counts.get("processed", 0)
        self.h5.flush()
        self.h5.close()
        self.log.close()


# %%
# First, get directories of each event that has waveforms (skip empty dirs)
if not os.path.exists(join(proc_dir, "event_reldirs.npy")):
    event_reldirs = []
    years = [el for el in listdir(waveforms_dir) if isdir(join(waveforms_dir, el))]
    for i in trange(len(years), desc="Parsing waveforms directory for events"):
        year = years[i]
        year_dir = join(waveforms_dir, year)
        jdays = listdir(year_dir)
        for jday in jdays:
            jday_dir = join(year_dir, jday)
            event_reldirs += [
                join(year, jday, el)
                for el in listdir(jday_dir)
                if len(listdir(join(waveforms_dir, year, jday, el))) > 0
            ]
    event_reldirs.sort()
    np.save(join(proc_dir, "event_reldirs.npy"), np.array(event_reldirs))
else:
    event_reldirs = np.load(join(proc_dir, "event_reldirs.npy")).tolist()
    print(
        f"Loaded {len(event_reldirs):,} event directories from {proc_dir}event_reldirs.npy"
    )

file_event_names = [event_reldir.split("/")[-1] for event_reldir in event_reldirs]
file_event_names_set = set(file_event_names)

# Load earthquake catalog
print("Reading earthquake catalog...", end="")
eq_df = pd.read_csv(eq_catalog_path)
# eq_df['event_name'] = eq_df['source'].values + eq_df['event_id'].values.astype(str)
len0 = len(eq_df)
print(f"Done. {len0:,} events loaded.")

event_names_set = set(eq_df["event_name"].values)

# confirm that no downloaded events are missing from catalog
missing_event_names = file_event_names_set - event_names_set
# assert len(missing_event_names) == 0, "ERROR: events missing from catalog"

# Drop missing events from catalog
len0 = len(eq_df)
eq_df = eq_df[eq_df["event_name"].isin(file_event_names_set)].reset_index(drop=True)
eq_df = eq_df.reset_index(drop=True)
eq_df["edatetime"] = [UTC(el) for el in eq_df["edatetime"].values.astype(str) + "Z"]
print(
    f"{len(eq_df):,} events with waveforms discovered. {len0 - len(eq_df):,} events dropped."
)

# Restrict the processing list to events present in the catalog, so every
# stored event is guaranteed to be resolvable at finalize/merge time
n_before = len(file_event_names)
file_event_names = [e for e in file_event_names if e in event_names_set]
if n_before != len(file_event_names):
    print(
        f"WARNING: {n_before - len(file_event_names):,} events with waveforms "
        f"are missing from the catalog and will be skipped."
    )

# Create mon and jday columns to help finding picks and waveforms
eq_df["mon"] = [el.month for el in eq_df["edatetime"].values]
eq_df["jday"] = [el.julday for el in eq_df["edatetime"].values]

# Make a lookup dict for event origins event_name: (elon, elat, edep, edatetime, emag)
event_origins = dict(
    zip(
        eq_df["event_name"],
        zip(
            eq_df["elon"],
            eq_df["elat"],
            eq_df["edep"],
            eq_df["edatetime"],
            eq_df["emag"],
        ),
    )
)

event_names_set = set(eq_df["event_name"].values)


print("Reading channel catalog...", end="")
cha_catalog = pd.read_csv(channel_catalog_path, sep="|", skiprows=1)
print(
    f"Done. {len(cha_catalog):,} unique channels loaded with columns {list(cha_catalog.columns)}"
)

print("Reading station catalog...", end="")
sta_catalog = pd.read_csv(station_catalog_path, sep="|", skiprows=1)
print(
    f"Done. {len(sta_catalog):,} unique stations loaded with columns {list(sta_catalog.columns)}"
)

# make a lookup dict for station locations station_name: (slon, slat, sele)
station_locations = dict(
    zip(
        sta_catalog["station_name"],
        zip(sta_catalog["slon"], sta_catalog["slat"], sta_catalog["sele"]),
    )
)
# PFR is missing from the catalog. This is the real location, but it doesn't even matter since it only has strainmeters not used in this study
station_locations["NC.PFR"] = (-120.487366, 35.910728, 434.0)

# make a lookup dict for channel locations channel_name: (slon, slat, sele)
channel_locations = dict(
    zip(
        cha_catalog["channel_name"],
        zip(cha_catalog["slon"], cha_catalog["slat"], cha_catalog["sele"]),
    )
)


pick_dict, n_events_picked, n_picks = load_picks_from_dir(phase_dir)

print("")
print("Pick information:")
print(f"Total events with picks: {n_events_picked:,}")
print(f"Total picks: {n_picks:,}")
print(f"Average picks per event: {n_picks/n_events_picked:.2f}")

# %%
# Finally, load the response lookup dict
eval_freqs = f_resample.copy()
eval_freqs[0] = f_resample[1] / 2
response_files = [
    response_dir + f for f in os.listdir(response_dir) if f.endswith(".xml")
]
response_lookup = build_response_lookup(response_files, eval_freqs)
# Response lookup:


# %%
def process_event(event_meta, pick_info):
    params = _worker_params
    sta_locs = _worker_sta_locs
    response_lookup = _worker_response_lookup

    event_name = event_meta["event_name"]
    elon = event_meta["elon"]
    elat = event_meta["elat"]
    edep = event_meta["edep"]
    emag = event_meta["emag"]
    edatetime = event_meta["edatetime"]
    eyear, ejulday = str(edatetime.year), f"{edatetime.julday:03d}"

    allowed_components = params["allowed_components"]
    allow_simple_correct = params["allow_simple_correct"]
    max_nt = params["max_nt"]
    f_corr = params["f_resample"].copy()
    f_corr[0] = f_corr[1] / 2  # fudge first point to avoid division by zero

    if len(pick_info[1]) == 0:
        return event_name, "no_picks", None

    # Store the event directory
    event_dir = join(params["waveforms_dir"], eyear, ejulday, event_name)
    if not os.path.exists(event_dir):
        return event_name, "missing_event_dir", None

    # get time window length for this event based on magnitude
    t_window, twin_idx = get_time_window_length(
        emag,
        params["min_twin"],
        params["max_twin"],
        params["M_min_twin"],
        params["M_max_twin"],
        params["d_twin"],
    )

    # load waveforms for this event
    if len([el for el in listdir(event_dir) if el.endswith(".ms")]) == 0:
        return event_name, "no_miniseed_files", None
    try:
        st = read(join(event_dir, "*.ms"), format="MSEED")
    except Exception:
        return event_name, "failed_to_read_miniseed", None

    n_traces_loaded = len(st)  # count before filtering, for bookkeeping

    st = obspy.Stream(
        [
            tr
            for tr in st
            if tr.get_id().split(".")[-1][-1].upper() in allowed_components
        ]
    )

    st = attach_distance_to_stream(st, elon, elat, sta_locs)

    # get picks for this event
    _, stnames, phases, picks, probs = pick_info
    
    # bugfix here thanks to claude
    pickdict = {s: (ph, t) for s, ph, t in zip(stnames, phases, picks) if ph == "P"}
    

    # filter stream to only include traces with picks, and only the channels we want
    st_picks = obspy.Stream()
    for tr in st:
        station_id = get_station_id(tr.get_id())
        if station_id in pickdict:
            phase, pick = pickdict[station_id]

            # hardcoded P only for now
            if phase == "P":
                st_picks.append(tr.copy())

    if len(st_picks) == 0:
        return event_name, "no_picks_on_available_channels", None

    # compute spectra
    deldist = []
    x2_list = []
    nt_list = []
    s1_list = []
    s2_list = []
    channel_names = []

    for tr in st_picks:
        tr_id = tr.get_id().lower()

        # filter out non-vertical components
        if tr_id[-1] != "z":
            continue

        corr = get_epoch_correction(tr.get_id(), edatetime, response_lookup)

        # Retry for CI network with location code 00 under blank location code.
        # FIX: use a separate variable so lowercase tr_id survives for the
        # simple-correct branch below.
        if corr is None and tr.stats.location == "00" and tr.stats.network == "CI":
            net, sta, loc, cha = tr.get_id().upper().split(".")
            retry_key = ".".join([net, sta, "", cha])
            corr = get_epoch_correction(retry_key, edatetime, response_lookup)

        if corr is None:
            if allow_simple_correct:
                # Simple correction from input units to displacement.
                # FIX: powers were inverted. Convention is s / corr, and corr
                # in the XML path is |displacement response|^2. To go from
                # velocity POWER to displacement POWER, divide by (2*pi*f)^2;
                # from acceleration POWER, divide by (2*pi*f)^4.
                fcorr = f_corr.copy()
                if tr_id[-2] == "n":  # accelerometer
                    power = 2
                elif tr_id[-2] == "h":  # velocity sensor
                    power = 1
                else:
                    continue
                corr = ((2 * np.pi * fcorr) ** power) ** 2
            else:
                continue

        if corr[0] == 0.0:
            corr[0] = corr[1] / 2

        # Resample if necessary
        if tr.stats.sampling_rate != params["sampling_rate"]:
            if tr.stats.sampling_rate == params["sampling_rate"] * 2:
                tr = tr.decimate(2)
            else:
                tr = tr.resample(params["sampling_rate"])

        # Get the pick time, relative to origin time
        _, t_pick = pickdict[get_station_id(tr.get_id())]

        # Compute time between origin and starttime (positive if starttime before origin)
        tdif = edatetime - tr.stats.starttime

        # make sure start time is before origin
        if tdif < 0:
            continue

        # Time array, relative to origin time
        t = tr.times() - tdif

        # Determine first and last indices of signal window
        is0 = np.argmin(np.abs((t) - (t_pick + params["t_buffer"])))
        is1 = is0 + int(t_window / tr.stats.delta)

        # Determine first and last indices of noise window, immediately preceding signal window
        in1 = is0
        in0 = in1 - int(t_window / tr.stats.delta)

        # Extract signal and noise windows
        x2 = tr.data[is0:is1]
        x1 = tr.data[in0:in1]

        t1 = t[in0:in1]

        if len(t1) == 0:
            continue
        if t1[0] < 0 and t1[-1] > 0:
            continue  # noise window straddles origin

        # If either window is too short, discard
        if (len(x2) * tr.stats.delta < t_window) | (
            len(x1) * tr.stats.delta < t_window
        ):
            continue

        #### SPECTRUM COMPUTATION ####
        # Direct use of mtspec functions, muuuch faster
        f2, s2_orig = mtspec_helper(
            x2,
            nw=params["nw"],
            kspec=params["kspec"],
            dt=tr.stats.delta,
            nfft=params["nffts"][twin_idx],
            iadapt=params["iadapt"],
            vn=params["vn"][twin_idx],
            lamb=params["lamb"][twin_idx],
        )
        f1, s1_orig = mtspec_helper(
            x1,
            nw=params["nw"],
            kspec=params["kspec"],
            dt=tr.stats.delta,
            nfft=params["nffts"][twin_idx],
            iadapt=params["iadapt"],
            vn=params["vn"][twin_idx],
            lamb=params["lamb"][twin_idx],
        )

        # Interpolate noise and signal to desired frequency resolution
        # Possible issue: interpolating a power spectrum in linear frequency
        # space smooths across bins non-uniformly
        if len(s2_orig) != len(params["f_resample"]):
            s2 = np.interp(params["f_resample"], f2, s2_orig)
            s1 = np.interp(params["f_resample"], f1, s1_orig)
        else:
            s2 = s2_orig
            s1 = s1_orig

        s2 = s2 / corr
        s1 = s1 / corr

        assert len(s2) == len(params["f_resample"])

        deldist.append(tr.stats.distance / 1000)
        x2_list.append(np.asarray(x2, dtype=np.float32))
        nt_list.append(len(x2))
        s1_list.append(s1.astype(np.float32))
        s2_list.append(s2.astype(np.float32))
        channel_names.append(tr.get_id())

    if len(channel_names) == 0:
        return event_name, "no_remaining_traces", None

    # Pad x2 waveforms to (n, max_nt) with NaN on the right
    n = len(channel_names)
    x2_padded = np.full((n, max_nt), np.nan, dtype=np.float32)
    for i, (w, nt) in enumerate(zip(x2_list, nt_list)):
        nt = min(nt, max_nt)
        x2_padded[i, :nt] = w[:nt]

    payload = {
        "s1": np.vstack(s1_list),
        "s2": np.vstack(s2_list),
        "x2": x2_padded,
        "x2_nt": np.asarray(nt_list, dtype=np.int32),
        "deldist": np.asarray(deldist, dtype=np.float32),
        "channel_names": np.asarray(channel_names, dtype="U16"),
        "n_traces_loaded": n_traces_loaded,
    }
    return event_name, "processed", payload


# %%
# ---------------------------------------------------------------------------
# Main processing loop: workers compute, parent writes to records.h5
# ---------------------------------------------------------------------------

warnings.filterwarnings(
    "ignore", message="invalid value encountered in divide", module="multitaper"
)

_worker_params = None
_worker_sta_locs = None
_worker_response_lookup = None


def _init_worker(params, sta_locs, response_lookup):
    global _worker_params, _worker_sta_locs, _worker_response_lookup
    _worker_params = params
    _worker_sta_locs = sta_locs
    _worker_response_lookup = response_lookup


def _make_args(event_name):
    elon, elat, edep, edatetime, emag = event_origins[event_name]
    event_meta = {
        "event_name": event_name,
        "elon": elon,
        "elat": elat,
        "edep": edep,
        "emag": emag,
        "edatetime": edatetime,
    }
    event_picks = pick_dict.get(event_name, (None, [], [], [], []))
    return event_meta, event_picks

n_traces_loaded_total = 0
counts = {}
initargs = (program_params, station_locations, response_lookup)

# 1) Read the commit log FIRST (doesn't need the h5 open)
already_processed, committed_rows = read_commit_log(h5_log_path)
events_to_process = [e for e in file_event_names if e not in already_processed]
print(f"{len(events_to_process):,} of {len(file_event_names):,} events to process.")

# 2) Create executor and force all workers to fork NOW, before any h5 handle exists
executor = ProcessPoolExecutor(
    max_workers=NWORKERS, initializer=_init_worker, initargs=initargs)
warmup = [executor.submit(os.getpid) for _ in range(NWORKERS)]
worker_pids = {f.result() for f in warmup}
print(f"{len(worker_pids)} workers up.")

# 3) NOW open/resume the store; no child can ever inherit its descriptor
h5, _ = open_or_resume_store(
    h5_path, h5_log_path, nf, max_nt, f_resample, program_params, cfg_params)
writer = StoreWriter(h5, h5_log_path, commit_every_rows=100_000)

events_to_process = [e for e in file_event_names if e not in already_processed]
print(f"{len(events_to_process):,} of {len(file_event_names):,} events to process.")

MAX_IN_FLIGHT = NWORKERS * 4   # workers x small multiple

try:
    with ProcessPoolExecutor(
        max_workers=32, initializer=_init_worker, initargs=initargs
    ) as executor:
        futures = {}
        event_iter = iter(events_to_process)
        pbar = tqdm(total=len(events_to_process), desc="Processing")

        def _submit_next():
            for event_name in event_iter:      # advances the shared iterator
                try:
                    event_meta, event_picks = _make_args(event_name)
                except Exception as e:
                    print(f"Error making args for event {event_name}: {e}")
                    pbar.update(1)
                    continue
                fut = executor.submit(process_event, event_meta, event_picks)
                futures[fut] = event_name
                return True
            return False

        # Prime the window
        while len(futures) < MAX_IN_FLIGHT and _submit_next():
            pass

        while futures:
            done = next(as_completed(futures))
            event_name_sub = futures.pop(done)
            try:
                event_name, status, payload = done.result()
            except Exception as e:
                event_name = event_name_sub
                status = f"exception: {str(e)[:80]}"
                payload = None
            if payload is not None:
                n_traces_loaded_total += payload.pop("n_traces_loaded")
            status = writer.add(event_name, status, payload)
            counts[status] = counts.get(status, 0) + 1
            pbar.update(1)
            _submit_next()                     # refill the window
        pbar.close()
finally:
    # Commit whatever is buffered even if interrupted; attrs written on close
    writer.h5.attrs["n_miniseed_traces_loaded"] = n_traces_loaded_total
    writer.close(status_counts=counts)

# print out counts summary
print("\nProcessing summary:")
total_processed = sum(counts.values())
for status, count in sorted(counts.items(), key=lambda kv: -kv[1]):
    print(f"  {status}: {count:,} events ({count/total_processed:.2%})")


# %%
# ---------------------------------------------------------------------------
# Finalize: rewrite records.h5 time-sorted (event time, then channel name)
# ---------------------------------------------------------------------------
def UTC_to_decimal_year(t):  # t is UTCDateTime
    y = t.year
    start = UTC(y, 1, 1).timestamp
    end = UTC(y + 1, 1, 1).timestamp
    return y + (t.timestamp - start) / (end - start)


t0 = time.time()
tmp_path = h5_path + ".sorting"

with h5py.File(h5_path, "r") as src:
    if src.attrs.get("time_sorted", False):
        print("Store already time-sorted; skipping finalize.")
        do_swap = False
    else:
        n = src["s2"].shape[0]
        print(f"Sorting {n:,} records...")

        # Build the sort key from the (small) string datasets only.
        # KeyError here means the store contains an event absent from the
        # currently loaded catalog (stale store vs. catalog) -- intentionally
        # loud so the divergence is investigated rather than papered over.
        event_names_b = src["event_names"][:]
        channel_names_b = src["channel_names"][:]
        eyears = {
            e: UTC_to_decimal_year(t)
            for e, t in zip(eq_df["event_name"], eq_df["edatetime"])
        }
        event_times = np.array([eyears[e.decode()] for e in event_names_b])
        sort_idx = np.lexsort((channel_names_b, event_times))

        with h5py.File(tmp_path, "w") as dst:
            for name in DATASETS:
                t1 = time.time()
                data = src[name][:]  # load one dataset fully into RAM
                data = data[sort_idx]  # reorder
                dst.create_dataset(
                    name, data=data, chunks=src[name].chunks, **COMPRESSION
                )
                del data
                print(f"  {name}: {time.time()-t1:.1f}s")
            dst.create_dataset("f", data=src["f"][:])
            for k, v in src.attrs.items():
                dst.attrs[k] = v
            dst.attrs["time_sorted"] = True
            dst.attrs["sorted_utc"] = datetime.now(timezone.utc).isoformat()
        do_swap = True

if do_swap:
    os.replace(tmp_path, h5_path)  # atomic swap
    print(f"Finalize done. ({time.time()-t0:.1f}s)")

# %%
# Quick verification: reopen the finalized store and print a summary
with h5py.File(h5_path, "r") as h5:
    print(f"records.h5 summary")
    print(f"------------------")
    for name in DATASETS + ["f"]:
        print(f"  {name:15s} {str(h5[name].shape):>18s} {h5[name].dtype}")
    print("")
    for k in sorted(h5.attrs):
        v = h5.attrs[k]
        v = str(v) if len(str(v)) < 100 else str(v)[:100] + "..."
        print(f"  {k}: {v}")