import os

from astropy.io import fits
import numpy as np

from .column_extraction_ols import extract_columns
from .rectmat_io import load_rectmat
from .resample import resample_to_common_grid


__all__ = ["extract_ifs_lenslet"]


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
    wavesol : ndarray
        Wavelengths, microns, same shape. Zero beyond the end of a spectrum.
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
    wavesol = np.zeros(shape, dtype=np.float64)
    flux_tc[tc, ly, lx] = flux
    err_tc[tc, ly, lx] = err
    wavesol[tc, ly, lx] = rectmat["WAVE"]
    return flux_tc, err_tc, wavesol


def save_extracted_cube_to_fits(
    wave_out: np.ndarray,
    cube_flux: np.ndarray,
    cube_err: np.ndarray,
    output_path: str,
) -> None:
    """
    Save an extracted IFS cube to a FITS file.

    Parameters
    ----------
    wave_out : ndarray
        Wavelength solution, microns. Shape (n_wave,) if resampled onto a
        common grid, or (max_trace_len, n_lens_y, n_lens_x) if native
        per-lenslet (see `extract_ifs_lenslet`).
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

    wave_hdr = fits.Header()

    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(cube_flux.astype(np.float32), name="FLUX"),
            fits.ImageHDU(cube_err.astype(np.float32), name="ERR"),
            fits.ImageHDU(wave_out.astype(np.float64), name="WAVE", header=wave_hdr),
        ],
    )
    hdul.writeto(output_path, overwrite=True)


# Main function user calls to extract a lenslet IFS cube from a raw detector frame
def extract_ifs_lenslet(
    data: np.ndarray,
    rectmat_path: str,
    output_wavesol: np.ndarray | None = None,
    interp_order: int = 1,
    error: np.ndarray = None,
    output_path: str = None,
) -> dict:
    """
    Main function user calls to extract a lenslet IFS cube from a raw
    detector frame, given a precomputed rectification matrix.

    Extraction is a column-by-column linear (weighted) least-squares solve
    against the rectification matrix: at each detector column, every
    lenslet trace passing through it is identified, and traces whose PSF
    footprints overlap on the detector are solved for jointly (deconvolving
    each trace's flux from its neighbours' contribution to shared pixels),
    while non-overlapping traces solve independently. Per-lenslet spectra
    are then resampled onto the caller-provided common wavelength grid
    `output_wavesol`. See `column_extraction_ols.extract_columns` and
    `resample.resample_to_common_grid` for details.

    Parameters
    ----------
    data : ndarray
        Raw detector image, shape (n_rows, n_cols).
    rectmat_path : str
        Path to the rectification matrix table, as written by `make_rectmat`.
    error : ndarray, optional
        Per-pixel 1-sigma error for `data`, same shape. If given, a
        weighted least-squares solve is used and the returned "err" is
        populated. If None (default), an unweighted least-squares solve
        is used and "err" is NaN — see `column_extraction_ols.extract_columns`.
    output_wavesol : ndarray, optional
        Common wavelength grid to resample every lenslet onto, shape
        (n_wave,), microns. Must be monotonically increasing. If None
        (default), no resampling is done and each lenslet's native
        (per-lenslet) wavelength solution and trace-column flux are
        returned instead — see "wave"/"flux"/"err" below.
    interp_order : int, optional
        Order of the polynomial for interpolation used to resample each lenslet's spectrum onto the common wavelength grid.
    output_path : str, optional
        If given, save the extracted cube (FLUX, ERR, WAVE extensions) here.

    Returns
    -------
    out : dict
        "wave" : ndarray, microns. Shape (n_wave,) if `output_wavesol` was
            given; otherwise shape (max_trace_len, n_lens_y, n_lens_x),
            the native per-lenslet wavelength solution.

        "flux" : ndarray, shape (n_wave, n_lens_y, n_lens_x) or
            (max_trace_len, n_lens_y, n_lens_x), matching "wave".

        "err"  : ndarray, same shape as "flux".
        "filepath" : str or None.
    """
    rectmat, header = load_rectmat(rectmat_path)
    flux, err = extract_columns(data, rectmat, err=error)
    flux_tc, err_tc, wavesol = unpack_spectra(
        rectmat,
        flux,
        err,
        (header["NSPATY"], header["NSPATX"]),
    )

    if output_wavesol is not None:
        cube_flux, cube_err = resample_to_common_grid(
            flux_tc,
            err_tc,
            wavesol,
            output_wavesol,
            order=interp_order,
        )
    else:
        # No common grid: fall back to each lenslet's native wavelength
        # solution and trace-column flux. Already wave-first
        # (max_trace_len, n_lens_y, n_lens_x), matching the resampled case.
        output_wavesol = wavesol
        cube_flux = flux_tc
        cube_err = err_tc

    out = {
        "wave": output_wavesol,
        "flux": cube_flux,
        "err": cube_err,
        "filepath": output_path,
    }

    if output_path is not None:
        save_extracted_cube_to_fits(output_wavesol, cube_flux, cube_err, output_path)

    return out
