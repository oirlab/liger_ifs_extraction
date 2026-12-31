import numpy as np

from .cube import save_extracted_cube_to_fits, unpack_spectra
from .rectmat_io import load_rectmat
from .resampling import resample_to_common_grid


__all__ = ["extract_ifs_slicer"]


# Main function user calls to extract a slicer IFS cube from a raw detector frame
def extract_ifs_slicer(
    data: np.ndarray,
    rectmat_path: str,
    output_wavesol: np.ndarray | None = None,
    interp_order: int = 1,
    error: np.ndarray = None,
    output_path: str = None,
) -> dict:
    """
    Main function user calls to extract a slicer IFS cube from a raw
    detector frame. This is the slicer-mode counterpart to
    `extract_ifs_lenslet`.

    Extraction is direct column-by-column pixel sampling: each spatial
    pixel of each slice sits on its own detector row (offset by an integer
    pixel from its neighbours -- see `simulate_raw_ifs_slicer_frame`), so
    unlike lenslet mode there is no PSF footprint overlap across the
    spatial axis to deconvolve. The detector pixel value at the fitted
    trace's nearest row (no PSF, no interpolation -- matching exactly how
    the forward simulator deposits it) is taken directly as that
    trace-column's flux. Per-slice spectra are then optionally resampled
    onto a common wavelength grid. See `resampling.resample_to_common_grid`
    for details.

    Parameters
    ----------
    data : ndarray
        Raw detector image, shape (n_rows, n_cols).
    rectmat_path : str
        Path to the rectification matrix table, as written by
        `make_rectmat_slicer`.
    output_wavesol : ndarray, optional
        Common wavelength grid to resample every slice onto, shape
        (n_wave,), microns. Must be monotonically increasing. Requires the
        rectification matrix to have a WAVE column. If None
        (default), no resampling is done and each slice's native
        (per-column) wavelength solution and trace-column flux are
        returned instead — see "wave"/"flux"/"err" below.
    interp_order : int, optional
        Order of the polynomial used to resample each spectrum onto the
        common wavelength grid; passed to `resample_to_common_grid`.
    error : ndarray, optional
        Per-pixel 1-sigma error for `data`, same shape. If given, the
        returned "err" is populated from the same nearest-row pixel as
        "flux". If None (default), "err" is NaN.
    output_path : str, optional
        If given, save the extracted cube (FLUX, ERR, WAVE extensions) here.

    Returns
    -------
    out : dict
        "wave" : ndarray, microns. Shape (n_wave,) if `output_wavesol` was
            given; otherwise shape (max_trace_len, n_spatial_pix, n_slices),
            the native per-slice wavelength solution. None if the
            rectification matrix has no WAVE column.

        "flux" : ndarray, shape (n_wave, n_spatial_pix, n_slices) or
            (max_trace_len, n_spatial_pix, n_slices), matching "wave".

        "err"  : ndarray, same shape as "flux".
        "filepath" : str or None.
    """
    rectmat, header = load_rectmat(rectmat_path)
    if output_wavesol is not None and "WAVE" not in rectmat.dtype.names:
        raise ValueError("output_wavesol needs a rectification matrix with a WAVE column.")

    rows, cols = rectmat["ROW_START"], rectmat["COL"]
    flux = data[rows, cols]
    err = np.full(len(rectmat), np.nan) if error is None else error[rows, cols]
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
