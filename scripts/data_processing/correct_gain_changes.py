# %%
# Project folder, from config.yaml
import sys
from pathlib import Path
repo_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.yaml").exists())
sys.path[:0] = [str(repo_dir), str(repo_dir / "lib")]
from helper_functions import load_config, load_spectra
project_dir = load_config(repo_dir / "config.yaml")["paths"]["project_dir"]  # ends with "/"

import numpy as np
import pandas as pd
from tqdm import trange, tqdm
import time
import os
from os import listdir
from os.path import join, isdir
import json
from obspy import UTCDateTime as UTC


# %%
# ---------- Directories ----------

# Uncorrected spectra, from compute_spectra.py
spectra_path = join(project_dir, "spectra/records.h5")

# Output directory (s1.npy, s2.npy, etc.; read by the nFI scripts)
proc_corrected_dir = join(project_dir, "spectra/gain_corrected/")

# Catalogs directory
catalogs_dir = join(project_dir, "catalogs/")

# Major events dir
major_events_dir = join(catalogs_dir, "major_events/")

# ---------- Parameters ----------
f_nyquist = 50.0

f_low = 4.0

dry_run = True

# ---------- Check for spectra file ----------
if not os.path.exists(spectra_path):
    raise FileNotFoundError(f"{spectra_path} not found. Run compute_spectra.py first.")

if not os.path.exists(major_events_dir):
    os.makedirs(major_events_dir)
if not os.path.exists(proc_corrected_dir):
    os.makedirs(proc_corrected_dir)

# ---------- Read catalogs and make mapping dicts ----------
t0 = time.time()
print("Reading catalogs...", end="")
eq_df = pd.read_csv(join(catalogs_dir, "event_catalog.csv"))
sta_catalog = pd.read_csv(
    join(catalogs_dir, "station_catalog.csv"), sep='|', skiprows=1
)
station_catalog = dict(zip(sta_catalog['station_name'], zip(sta_catalog['slon'], sta_catalog['slat'], sta_catalog['sele'])))

# make a dict mapping for event_name to 
eq_df['etime'] = pd.to_datetime(eq_df['edatetime'])
# Convert to ns first: pandas 3 may store datetimes in microseconds
eq_df['eyear'] = (eq_df['etime'].values.astype('datetime64[ns]').astype('int64') / 1E9) / (60*60*24*365.25) + 1970
eyears = {e: float(t) for e, t in zip(eq_df['event_name'].values, eq_df['eyear'].values)}
edatetimes = {e: t for e, t in zip(eq_df['event_name'].values, eq_df['edatetime'].values)}

print(f"Done. {len(eq_df):,} events, {len(sta_catalog):,} stations. "
      f"({time.time()-t0:.2f}s)")

t0 = time.time()
print("Loading spectra...", end="")

# s2 (signal) first, then s1 (noise)
spectra_mmap, noise_mmap, event_names, channel_names, deldist = load_spectra(spectra_path)
print(f"Done. ({time.time()-t0:.2f}s)")

# ---------- Sort all arrays by event time ----------
t0 = time.time()
print("Sorting arrays by event time...", end="")

# Build time array from event_names via the eyears dict
# (eyears must be defined before this block)
event_times = np.array([eyears[e] for e in event_names])

# Lexsort: primary key is time, secondary is channel_name so that within
# a given event, channels are grouped (stable, deterministic ordering).
sort_idx = np.lexsort((channel_names, event_times))

spectra_mmap  = spectra_mmap[sort_idx]
noise_mmap    = noise_mmap[sort_idx]
event_names   = event_names[sort_idx]
channel_names = channel_names[sort_idx]
deldist       = deldist[sort_idx]

print(f"Done. ({time.time()-t0:.2f}s)")

bad_idx = np.where(np.logical_or(np.isnan(spectra_mmap[:,0]), np.isnan(noise_mmap[:,0])))[0]

spectra_mmap = np.delete(spectra_mmap, bad_idx, axis=0)
noise_mmap = np.delete(noise_mmap, bad_idx, axis=0)
event_names = np.delete(event_names, bad_idx, axis=0)
channel_names = np.delete(channel_names, bad_idx, axis=0)
deldist = np.delete(deldist, bad_idx, axis=0)

nf = spectra_mmap.shape[1]
f = np.linspace(0, f_nyquist, nf)

i_f_low = np.argmin(np.abs(f - f_low))
if0 = i_f_low-1
if1 = i_f_low+2

print(f"Done. Shape: {spectra_mmap.shape}. ({time.time()-t0:.2f}s)")
print("")
print(f"Noise levels will be computed for frequencies {f[if0]:.2f}-{f[if1]:.2f} Hz (inclusive).")

X = np.mean(np.log10(noise_mmap[:, if0:if1]), axis=1)
print("Done.")


# %% [markdown]
# ## Download major events in study region to compare against
# Also, define distances that an earthquake will be considered for given its magnitude

# %%
import pandas as pd
import re
from pathlib import Path

csv_path = join(major_events_dir, "usgs_events.csv")

if not os.path.exists(csv_path):
    usgs_url = "https://earthquake.usgs.gov/fdsnws/event/1/query.csv?starttime=1995-01-01%2000:00:00&endtime=2025-01-01%2000:00:00&maxlatitude=44.298&minlatitude=30.512&maxlongitude=-108.94&minlongitude=-127.837&minmagnitude=5&orderby=time"
    df = pd.read_csv(usgs_url)
    df.to_csv(csv_path, index=False)
else:
    df = pd.read_csv(csv_path)

def parse_place(place_str):
    """Extract city/locality from USGS place string like '77 km WNW of Petrolia, CA'."""
    m = re.search(r'of\s+(.+?),\s*\w+$', str(place_str))
    if m:
        return m.group(1)
    # fallback: named events like "2024 Parker Butte, Nevada Earthquake"
    m = re.search(r'\d{4}\s+(.+?)\s+Earthquake', str(place_str), re.IGNORECASE)
    if m:
        return m.group(1).split(',')[0].split(' ')[0]
    return str(place_str).split(' ')[0]

major_events = {}
for _, row in df.iterrows():
    city = parse_place(row['place'])
    name = f"M{row['mag']:.1f} {city}"
    # handle duplicate names
    if name in major_events:
        i = 2
        while f"{name} ({i})" in major_events:
            i += 1
        name = f"{name} ({i})"
    major_events[name] = {
        'elat': row['latitude'],
        'elon': row['longitude'],
        'depth': row['depth'],
        'mag': row['mag'],
        'magType': row['magType'],
        'time': row['time'],
        'id': row['id'],
        'place': row['place'],
    }

for key, value in major_events.items():
    # Same decimal-year formula as eyear above, so the two are comparable
    event_time = pd.to_datetime(value["time"])
    event_year = event_time.timestamp() / (60*60*24*365.25) + 1970
    value["event_year"] = event_year

print(f"{len(major_events)} events parsed")
for k in list(major_events)[:5]:
    print(f"  {k}: M{major_events[k]['mag']} @ ({major_events[k]['elat']:.2f}, {major_events[k]['elon']:.2f})")



# these are the ranges that, if under a certain magnitude, major_events will be plotted for if less than distance from station
mag_range = {
    5.5: (25, 0.5),
    6.0: (50, 1.0),
    6.5: (100, 1.5),
    7.0: (200, 2.0),
    7.5: (600, 2.5),
}
mag_bins = sorted(mag_range.items(), reverse=True)

# %% [markdown]
# ## Correct for undocumented gain changes

# %%
def binseg(x, sigma, min_size=30, max_bkps=8, pen_factor=1.0):
    """Recursive binary segmentation for mean-shift detection."""
    pen = pen_factor * (sigma ** 2) * np.log(len(x))
    bkps = []

    def _split(start, end):
        if end - start < 2 * min_size or len(bkps) >= max_bkps:
            return
        best_cost_reduction = 0
        best_idx = None
        seg = x[start:end]
        total_mean = seg.mean()
        total_cost = np.sum((seg - total_mean) ** 2)

        for i in range(start + min_size, end - min_size):
            left = x[start:i]
            right = x[i:end]
            split_cost = np.sum((left - left.mean())**2) + np.sum((right - right.mean())**2)
            reduction = total_cost - split_cost
            if reduction > best_cost_reduction:
                best_cost_reduction = reduction
                best_idx = i

        if best_idx is not None and best_cost_reduction > pen:
            bkps.append(best_idx)
            _split(start, best_idx)
            _split(best_idx, end)

    _split(0, len(x))
    if 0 not in bkps: 
        bkps.append(0)
    return sorted(bkps)

def determine_average_sigma(x, window_pct=0.01, overlap_pct=0.2, percentile=50):
    # Split data into windows, compute std of each, and return the lowest 
    # percentile of the standard deviations. This is to estimate noise levels
    # in data that has sudden shifts
    assert overlap_pct < 1, "Overlap must be less than 1"
    window_size = max(int(window_pct * len(x)), 3)
    window_step = window_size - int(overlap_pct * window_size)
    window_step = max(window_step, 1)
    windows = [x[i:min(i+window_size, len(x))] for i in range(0, len(x)-1, window_step)]
    stds = [np.std(w) for w in windows]
    return np.percentile(stds, percentile)

def determine_average_median(x, window_pct=0.01, overlap_pct=0.2, percentile=50):
    # Split data into windows, compute median of each, and return the lowest 
    # percentile of the medians. This is to estimate noise levels
    # in data that has sudden shifts
    assert overlap_pct < 1, "Overlap must be less than 1"
    window_size = max(int(window_pct * len(x)), 3)
    window_step = window_size - int(overlap_pct * window_size)
    window_step = max(window_step, 1)
    windows = [x[i:min(i+window_size, len(x))] for i in range(0, len(x)-1, window_step)]
    stds = [np.median(w) for w in windows]
    return np.percentile(stds, percentile)

def correct_data_from_breakpoints(x, bkps, correct_to=None):
    if correct_to is None:
        correct_to = np.median(x)
    x_out = x.copy()
    corrections = np.zeros(len(bkps), dtype=float)
    for i, bk in enumerate(bkps):
        b1 = bkps[i]
        b2 = bkps[i+1] if i < len(bkps)-1 else len(x)
        corrections[i] = np.median(x_out[b1:b2]) - correct_to
        x_out[b1:b2] = x_out[b1:b2] - corrections[i]
    return x_out, corrections

def validate_breakpoints_against_nearby_events(t, bkps, events, tol_days=5):
    """
    Discard breakpoints that fall within tol_days of any nearby event.
    
    Parameters
    ----------
    t : array-like
        Time in decimal years.
    bkps : array-like of int
        Indices into t marking detected breakpoints.
    events : dict
        Nearby events, as returned by filter_nearby_events. Each value must
        have an 'event_year' key (decimal year).
    tol_days : float
        Breakpoints within this many days of an event are discarded.
    
    Returns
    -------
    np.ndarray
        Filtered breakpoint indices.
    """
    bkps = np.asarray(bkps)
    if len(bkps) == 0:
        return bkps
    
    t = np.asarray(t)
    tol_years = tol_days / 365.25
    
    bkp_times = t[bkps]
    event_times = np.array([ev['event_year'] for ev in events.values()])
    
    if len(event_times) == 0:
        return bkps
    
    # Pairwise time differences: shape (n_bkps, n_events)
    dt = np.abs(bkp_times[:, None] - event_times[None, :])
    keep = np.all(dt > tol_years, axis=1)
    
    return bkps[keep]

def discard_small_offset_breakpoints(x, bkps, tol=0.05):
    # tol: discard breakpoints within tol*median of x
    med = determine_average_median(x)
    # print(med)
    bkps_out = []
    last_seg_med = np.median(x)
    for i in range(len(bkps)):
        b0 = bkps[i]
        b1 = bkps[i+1] if i < len(bkps)-1 else len(x)
        seg_med = np.median(x[b0:b1])
        pct_dif = (med - seg_med) / med
        last_seg_pct_dif = (last_seg_med - seg_med) / last_seg_med
        # print(f"segment {b0}-{b1}: {pct_dif:.2%}, and {last_seg_pct_dif:.2%} from last segment")
        if (np.abs(pct_dif) > tol) or (np.abs(last_seg_pct_dif) > tol):
            bkps_out.append(int(b0))
        last_seg_med = seg_med
    if 0 not in bkps_out:
        bkps_out.append(0)
    return sorted(bkps_out)

def correct_spectra_from_breakpoints(S, bkps, corrections):
    S_out = S.copy()
    for i, bk in enumerate(bkps):
        b0 = bkps[i]
        b1 = bkps[i+1] if i < len(bkps)-1 else len(S)
        S_out[b0:b1,:] = S_out[b0:b1,:] - corrections[i]
    return S_out

def filter_nearby_events(events, slon, slat, sele, mag_bins=mag_bins, ):
    nearby_events = {}
    for name, ev in events.items():

        elon, elat = ev['elon'], ev['elat']
        mag = ev['mag']

        dist = haversine_np(slon, slat, elon, elat)

        for mag_threshold, (max_dist, lw) in mag_bins:
            if mag >= mag_threshold:
                if dist < max_dist:
                    nearby_events[name] = ev
                break

    return nearby_events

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
    
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    
    c = 2 * np.arcsin(np.sqrt(a))
    km = 6378.137 * c
    return km

# %%
# in discard_small_offset_breakpoints, APPEND b0 INSTEAD???

unique_channel_names = np.unique(channel_names)
print(f"{len(unique_channel_names)} unique channels.")

s2_corr = spectra_mmap.copy()
s1_corr = noise_mmap.copy()

total_corrected_records = 0

for channel_name in tqdm(unique_channel_names):
    idx = np.where(channel_names == channel_name)[0]
    if len(idx) < 10: continue
    y1 = X[idx]

    t_year = np.array([eyears[e] for e in event_names[idx]])

    # Make sure t_year is increasing
    if any(np.diff(t_year) < 0):
        raise ValueError("t_year is not monotonically increasing")
    med = np.median(y1)

    station_name = '.'.join(channel_name.split('.')[:2])
    slon, slat, sele = station_catalog[station_name]
    nearby_events = filter_nearby_events(major_events, slon, slat, sele, mag_bins=mag_bins)

    # Split into segments using binseg
    # y1_sigma = np.median(np.abs(np.diff(y1))) / 0.6745
    y1_std = determine_average_sigma(y1, percentile=50)

    pen_factor = 10

    y1_bkps = binseg(y1, y1_std, min_size=int(len(y1)*0.05), max_bkps=10, pen_factor=pen_factor)

    y1_bkps_final = validate_breakpoints_against_nearby_events(t_year, y1_bkps, nearby_events, tol_days=5)
    y1_bkps_final = discard_small_offset_breakpoints(y1, y1_bkps_final, tol=0.01)
    y1_corrected, corrections = correct_data_from_breakpoints(y1, y1_bkps_final, correct_to=med)

    noise_corrected   = correct_spectra_from_breakpoints(np.log10(s1_corr[idx,:]), y1_bkps_final, corrections)
    spectra_corrected = correct_spectra_from_breakpoints(np.log10(s2_corr[idx,:]), y1_bkps_final, corrections)

    s1_corr[idx,:] = 10**(noise_corrected)
    s2_corr[idx,:] = 10**(spectra_corrected)

    total_corrected_records += len(idx)


if not dry_run:
    np.save(join(proc_corrected_dir, "s1.npy"), s1_corr)
    np.save(join(proc_corrected_dir, "s2.npy"), s2_corr)
    np.save(join(proc_corrected_dir, "deldist.npy"), deldist)
    np.save(join(proc_corrected_dir, "channel_names.npy"), channel_names)
    np.save(join(proc_corrected_dir, "event_names.npy"), event_names)


# %%
pd.Series(channel_names).value_counts()

# %%
# import matplotlib.pyplot as plt
# plt.figure(figsize=(10,3))
# plt.scatter(np.arange(len(t_year)-1), np.diff(t_year), c='k', s=1, edgecolors='none')
# plt.ylim([-0.1, 0.1])
# plt.show()


