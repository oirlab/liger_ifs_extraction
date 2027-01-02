import numpy as np

from .cube import save_extracted_cube_to_fits
from .resampling import resample_to_common_grid


__all__ = ["extract_ifs_slicer"]

# Number of detector rows that one spatial pixel covers
Nrows_per_pix = 2


# Main function user calls to extract a slicer IFS cube from a raw detector frame
def extract_ifs_slicer(
    data: np.ndarray,
    first_row: np.ndarray,
    wave: np.ndarray | None = None,
    Nspatial_pix: int = 45,
    output_wavesol: np.ndarray | None = None,
    interp_order: int = 1,
    error: np.ndarray | None = None,
    output_path: str | None = None,
) -> dict:
    """
    Extracts a slicer IFS cube from a raw detector frame.

    The flux of each spatial pixel at each detector column is the sum of the
    two detector rows that it covers. There is no PSF and no rectification
    matrix, so detector pixels shared by two slices are counted in both. The
    spectra are then optionally resampled onto a common wavelength grid. See
    `resampling.resample_to_common_grid` for details.

    Parameters
    ----------
    data : ndarray
        Raw detector image, shape (Nrows, Ncols).
    first_row : ndarray
        The detector row where each slice starts at each detector column, shape
        (Nslices, Ncols). Spatial pixel `j` covers the rows `first_row + 2 * j`
        and `first_row + 2 * j + 1`. NaN where the slice has no light. For
        simulated frames, `ligersim.raw_ifs.get_slicer_traces` gives `first_row`
        and `wave`.
    wave : ndarray, optional
        The wavelength in microns at the same positions, with the same shape.
        If None (default), no wavelengths are returned.
    Nspatial_pix : int, optional
        Number of spatial pixels per slice. Default 45.
    output_wavesol : ndarray, optional
        Common wavelength grid to resample every spectrum onto, shape
        (Nwave,), microns. Must be monotonically increasing. Requires `wave`.
        If None (default), no resampling is done and every spectrum keeps its
        own wavelengths.
    interp_order : int, optional
        Order of the polynomial used to resample each spectrum onto the
        common wavelength grid; passed to `resample_to_common_grid`. Default 1.
    error : ndarray, optional
        Per-pixel 1-sigma error for `data`, same shape. If given, the
        returned "err" is the quadrature sum over the same detector rows as
        "flux". If None (default), "err" is NaN.
    output_path : str, optional
        If given, save the extracted cube (FLUX, ERR, WAVE extensions) here.

    Returns
    -------
    out : dict
        "wave" : ndarray, microns. Shape (Nwave,) if `output_wavesol` was
            given; otherwise shape (max_trace_len, Nspatial_pix, Nslices),
            the wavelengths of every spectrum, and zero beyond its end. None if
            `wave` is None.

        "flux" : ndarray, shape (Nwave, Nspatial_pix, Nslices) or
            (max_trace_len, Nspatial_pix, Nslices), matching "wave". NaN
            where a spatial pixel is not fully on the detector.

        "err"  : ndarray, same shape as "flux".
        "filepath" : str or None.
    """
    if output_wavesol is not None and wave is None:
        raise ValueError("output_wavesol needs the wavelengths of the slices (wave).")

    Nrows = data.shape[0]
    Nslices = first_row.shape[0]
    has_light = np.isfinite(first_row)
    shape = (np.max(np.sum(has_light, axis=1)), Nspatial_pix, Nslices)
    cube_flux = np.full(shape, np.nan, dtype=np.float32)
    cube_err = np.full(shape, np.nan, dtype=np.float32)
    wavesol = None if wave is None else np.zeros(shape, dtype=np.float64)

    for i in range(Nslices):
        cols = np.flatnonzero(has_light[i])
        slice_first_row = first_row[i, cols].astype(np.int64)
        if wave is not None:
            wavesol[: len(cols), :, i] = wave[i, cols][:, None]
        for j in range(Nspatial_pix):
            row = slice_first_row + Nrows_per_pix * j
            k = np.flatnonzero((row >= 0) & (row + Nrows_per_pix <= Nrows))
            rows = row[k] + np.arange(Nrows_per_pix)[:, None]
            cube_flux[k, j, i] = np.sum(data[rows, cols[k]], axis=0)
            if error is not None:
                cube_err[k, j, i] = np.sqrt(np.sum(error[rows, cols[k]] ** 2, axis=0))

    if output_wavesol is not None:
        cube_flux, cube_err = resample_to_common_grid(
            cube_flux,
            cube_err,
            wavesol,
            output_wavesol,
            order=interp_order,
        )
        wavesol = output_wavesol

    out = {
        "wave": wavesol,
        "flux": cube_flux,
        "err": cube_err,
        "filepath": output_path,
    }

    if output_path is not None:
        save_extracted_cube_to_fits(wavesol, cube_flux, cube_err, output_path)

    return out
