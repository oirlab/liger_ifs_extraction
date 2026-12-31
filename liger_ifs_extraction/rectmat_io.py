import os

from astropy.io import fits
import numpy as np


__all__ = ["make_rectmat_dtype", "save_rectmat_to_fits", "load_rectmat"]


def make_rectmat_dtype(Nrows: int, has_wave: bool = True) -> np.dtype:
    """
    Returns the data type of one row of the rectification matrix table.

    Each table row describes one spectrum at one detector column.

    Parameters
    ----------
    Nrows : int
        Number of detector rows that the weights of one table row cover.
    has_wave : bool, optional
        Whether the table has a WAVE column. Use False when the wavelengths
        have not been measured yet. Default True.

    Returns
    -------
    dtype : np.dtype
        COL : detector column.
        ROW_START : detector row of the first weight.
        SPATIAL_Y, SPATIAL_X : spatial position of the spectrum in the cube
        (lenslet y and x, or spatial pixel and slice).
        WAVE : wavelength, microns. Left out if `has_wave` is False.
        WEIGHTS : weights for detector rows ROW_START, ROW_START + 1, ...
        All indices count from 0.
    """
    columns = [
        ("COL", np.int16),
        ("ROW_START", np.int16),
        ("SPATIAL_Y", np.int16),
        ("SPATIAL_X", np.int16),
    ]
    if has_wave:
        columns.append(("WAVE", np.float64))
    columns.append(("WEIGHTS", np.float32, (Nrows,)))
    return np.dtype(columns)


def save_rectmat_to_fits(rectmat: np.ndarray, header: dict, output_path: str) -> None:
    """
    Saves a rectification matrix table to a FITS file.

    Parameters
    ----------
    rectmat : ndarray
        Table with the columns given in `make_rectmat_dtype`, sorted by COL.
    header : dict
        Header keywords, as returned by `ligersim.raw_ifs.make_rectmat`.
    output_path : str
        Path to write the FITS file, with a "RECTMAT" extension. The parent
        directory is created if needed.
    """
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    hdu = fits.BinTableHDU(rectmat, header=fits.Header(header), name="RECTMAT")
    if "WAVE" in rectmat.dtype.names:
        hdu.columns["WAVE"].unit = "um"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(output_path, overwrite=True)


def load_rectmat(rectmat_path: str) -> tuple:
    """
    Loads a rectification matrix table from a FITS file.

    Parameters
    ----------
    rectmat_path : str
        Path to a file written by `save_rectmat_to_fits`.

    Returns
    -------
    rectmat : ndarray
        Table with the columns given in `make_rectmat_dtype`, sorted by COL.
        It has a WAVE column only if the file does.
    header : fits.Header
        Header of the table.
    """
    with fits.open(rectmat_path) as hdul:
        data = hdul["RECTMAT"].data
        header = hdul["RECTMAT"].header
        weights = data["WEIGHTS"].reshape(len(data), -1)
        has_wave = "WAVE" in data.names
        rectmat = np.empty(len(data), dtype=make_rectmat_dtype(weights.shape[1], has_wave))
        for name in ("COL", "ROW_START", "SPATIAL_Y", "SPATIAL_X"):
            rectmat[name] = data[name]
        if has_wave:
            rectmat["WAVE"] = data["WAVE"]
        rectmat["WEIGHTS"] = weights
    return rectmat, header
