import os

from astropy.io import fits
import numpy as np


def unpack_spectra(
    rectmat: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    spatial_shape: tuple[int, int],
) -> tuple:
    """
    Arranges the flux of each rectification matrix table row into a cube of spectra.

    Parameters
    ----------
    rectmat : ndarray
        Rectification matrix table, sorted by COL.
    flux, err : ndarray
        Flux and error for each row of `rectmat`.
    spatial_shape : tuple
        Spatial shape of the cube, (n_lens_y, n_lens_x).

    Returns
    -------
    flux_tc, err_tc : ndarray
        Flux and error of every spectrum in order of detector column, shape
        (max_trace_len, n_lens_y, n_lens_x). NaN beyond the end of a spectrum.
    wavesol : ndarray or None
        Wavelengths, microns, same shape. Zero beyond the end of a spectrum.
        None if `rectmat` has no WAVE column.
    """
    ly = rectmat["SPATIAL_Y"].astype(np.int64)
    lx = rectmat["SPATIAL_X"].astype(np.int64)

    # Position of each table row within its own spectrum
    index_1d = ly * spatial_shape[1] + lx
    trace_lengths = np.bincount(index_1d, minlength=spatial_shape[0] * spatial_shape[1])
    order = np.argsort(index_1d, kind="stable")
    tc = np.empty(len(rectmat), dtype=np.int64)
    first = np.cumsum(trace_lengths) - trace_lengths
    tc[order] = np.arange(len(rectmat)) - first[index_1d[order]]

    shape = (trace_lengths.max(), *spatial_shape)
    flux_tc = np.full(shape, np.nan, dtype=np.float32)
    err_tc = np.full(shape, np.nan, dtype=np.float32)
    flux_tc[tc, ly, lx] = flux
    err_tc[tc, ly, lx] = err

    wavesol = None
    if "WAVE" in rectmat.dtype.names:
        wavesol = np.zeros(shape, dtype=np.float64)
        wavesol[tc, ly, lx] = rectmat["WAVE"]
    return flux_tc, err_tc, wavesol


def save_extracted_cube_to_fits(
    wave_out: np.ndarray | None,
    cube_flux: np.ndarray,
    cube_err: np.ndarray,
    output_path: str,
) -> None:
    """
    Save an extracted IFS cube to a FITS file.

    Parameters
    ----------
    wave_out : ndarray or None
        Wavelength solution, microns. Shape (n_wave,) if resampled onto a
        common grid, or (max_trace_len, n_lens_y, n_lens_x) if native
        per-lenslet (see `extract_ifs_lenslet`). If None, no "WAVE"
        extension is written.
    cube_flux, cube_err : ndarray
        Flux and its 1-sigma error, same leading/trailing shape convention
        as `wave_out`: (n_wave, n_lens_y, n_lens_x) or
        (max_trace_len, n_lens_y, n_lens_x).
    output_path : str
        Path to write the FITS file. Extensions: "FLUX", "ERR", "WAVE".
        Parent directory is created if needed.
    """
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(cube_flux.astype(np.float32), name="FLUX"),
            fits.ImageHDU(cube_err.astype(np.float32), name="ERR"),
        ],
    )
    if wave_out is not None:
        hdul.append(fits.ImageHDU(wave_out.astype(np.float64), name="WAVE"))
    hdul.writeto(output_path, overwrite=True)
