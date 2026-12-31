import os
import yaml
from pathlib import Path
 
 
def load_config(config_path=None):
    """Load config.yaml, expand ~ and $VARS, and resolve repo-relative paths.
 
    Repo-relative paths (figure_dir, waveforms_temp_dir) are resolved relative
    to the directory containing the config file, so a fresh clone works with no
    edits. Absolute paths in the config are left untouched. dataset_dir and its
    sub-paths are joined into full paths for convenience.
    """
    # Locate config.yaml next to this file. In a .py script, __file__ works.
    # In a notebook, __file__ is undefined, so fall back to the cwd.
    if config_path is None:
        try:
            here = Path(__file__).resolve().parent
        except NameError:  # running in a notebook
            here = Path.cwd()
        config_path = here / "config.yaml"
    config_path = Path(config_path).resolve()
 
    if not config_path.is_file():
        raise FileNotFoundError(
            f"{config_path} not found. Copy config.example.yaml to config.yaml "
            f"and edit it for your machine."
        )
 
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
 
    base = config_path.parent  # repo-relative paths resolve against this
 
    def resolve(p):
        """Expand ~ and $VARS; make relative paths relative to the config dir."""
        p = Path(os.path.expandvars(os.path.expanduser(str(p))))
        return p if p.is_absolute() else (base / p)
 
    paths = cfg["paths"]
    storage_dir = resolve(paths["storage_dir"])
    project_dir = resolve(paths["project_dir"])

    assert storage_dir.is_dir(), f"storage_dir {storage_dir} does not exist."
    assert project_dir.is_dir(), f"project_dir {project_dir} does not exist."

    project_dir_subdirs = cfg['paths']['project_dir_subdirs']
    storage_dir_subdirs = cfg['paths']['storage_dir_subdirs']

    # resolve all the required subdirs
    for subdir in ["catalogs", "figures", "results", "waveforms", "waveforms_temp"]:
        if subdir in project_dir_subdirs:
            name = subdir + "_dir"
            paths[name] = resolve(project_dir / subdir)
        elif subdir in storage_dir_subdirs:
            name = subdir + "_dir"
            paths[name] = resolve(storage_dir / subdir)
        else:
            raise ValueError(f"Subdirectory {subdir} not found in project_dir_subdirs or storage_dir_subdirs.")

    paths['figure_dir'] = paths['figures_dir']
    paths['eq_catalog_filepath'] = paths['catalogs_dir'] / paths['eq_catalog_filename']
    paths['station_catalog_filepath'] = paths['catalogs_dir'] / paths['station_catalog_filename']
    paths['channel_catalog_filepath'] = paths['catalogs_dir'] / paths['channel_catalog_filename']
    cfg['paths'] = {**paths, **cfg["paths"]}

    return cfg


def load_spectra(path):
    """Load P-wave spectra from a records.h5 file or a folder of .npy arrays.

    Parameters
    ----------
    path : str or Path
        Either an HDF5 file written by compspec_modified.py, or a folder with
        s1.npy, s2.npy, event_names.npy, channel_names.npy and deldist.npy.

    Returns
    -------
    s2, s1 : (nrecords, nfreq) float32 arrays, signal and noise power spectra.
        Read fully into memory from .h5; read-only memory maps from .npy.
    event_names, channel_names : (nrecords,) object arrays of str
    deldist : (nrecords,) float32 array, event-station distance (km)

    Row order differs between the two formats (.h5 is sorted by event time,
    then channel), so never mix arrays from different sources.
    """
    import numpy as np

    path = Path(path)

    if path.is_dir():
        s2 = np.load(path / "s2.npy", mmap_mode="r")
        s1 = np.load(path / "s1.npy", mmap_mode="r")
        event_names = np.load(path / "event_names.npy", allow_pickle=True)
        channel_names = np.load(path / "channel_names.npy", allow_pickle=True)
        deldist = np.load(path / "deldist.npy")
    else:
        import h5py
        import hdf5plugin  # noqa: F401 (registers the compression filter)

        with h5py.File(path, "r") as h5:
            s2 = h5["s2"][:]
            s1 = h5["s1"][:]
            # Stored as bytes; convert to str so they match the catalogs
            event_names = h5["event_names"][:].astype("U").astype(object)
            channel_names = h5["channel_names"][:].astype("U").astype(object)
            deldist = h5["deldist"][:]

    n = len(s2)
    assert all(len(a) == n for a in (s1, event_names, channel_names, deldist)), (
        f"Arrays in {path} have different lengths."
    )
    return s2, s1, event_names, channel_names, deldist
