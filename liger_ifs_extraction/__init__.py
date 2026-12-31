try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"

from .column_extraction_ols import extract_columns
from .lenslet import extract_ifs_lenslet
from .rectmat_io import load_rectmat, make_rectmat_dtype, save_rectmat_to_fits
from .resampling import rebin_spectrum, resample_to_common_grid
from .slicer import extract_ifs_slicer


__all__ = [
    "extract_columns",
    "extract_ifs_lenslet",
    "extract_ifs_slicer",
    "load_rectmat",
    "make_rectmat_dtype",
    "rebin_spectrum",
    "resample_to_common_grid",
    "save_rectmat_to_fits",
]
