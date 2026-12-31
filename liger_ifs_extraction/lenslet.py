import numpy as np

from .column_extraction_ols import extract_columns
from .cube import save_extracted_cube_to_fits, unpack_spectra
from .rectmat_io import load_rectmat
from .resampling import resample_to_common_grid


__all__ = ["extract_ifs_lenslet"]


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
    `resampling.resample_to_common_grid` for details.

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
        (n_wave,), microns. Must be monotonically increasing. Requires the
        rectification matrix to have a WAVE column. If None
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
            the native per-lenslet wavelength solution. None if the
            rectification matrix has no WAVE column.

        "flux" : ndarray, shape (n_wave, n_lens_y, n_lens_x) or
            (max_trace_len, n_lens_y, n_lens_x), matching "wave".

        "err"  : ndarray, same shape as "flux".
        "filepath" : str or None.
    """
    rectmat, header = load_rectmat(rectmat_path)
    if output_wavesol is not None and "WAVE" not in rectmat.dtype.names:
        raise ValueError("output_wavesol needs a rectification matrix with a WAVE column.")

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
