"""Tests of the slicer extraction on a small made-up detector, where the answer is known exactly."""

from astropy.io import fits
import numpy as np
import pytest

from liger_ifs_extraction import extract_ifs_slicer


NROWS, NCOLS = 16, 20
IMAGE = np.arange(NROWS * NCOLS, dtype=np.float32).reshape(NROWS, NCOLS)

# Two slices of three spatial pixels each, on rows 1-6 and 9-14
FIRST_ROW = np.array([np.full(NCOLS, 1.0), np.full(NCOLS, 9.0)])
WAVE_1D = np.linspace(2.0, 2.1, NCOLS)
WAVE = np.array([WAVE_1D, WAVE_1D])


def test_rows_of_each_spatial_pixel_are_added():
    out = extract_ifs_slicer(IMAGE, FIRST_ROW, WAVE, Nspatial_pix=3)
    assert out["flux"].shape == (NCOLS, 3, 2)
    for i, first_row in enumerate((1, 9)):
        for j in range(3):
            row = first_row + 2 * j
            np.testing.assert_array_equal(out["flux"][:, j, i], IMAGE[row] + IMAGE[row + 1])


def test_error_is_added_in_quadrature():
    error = np.full_like(IMAGE, 3)
    out = extract_ifs_slicer(IMAGE, FIRST_ROW, WAVE, Nspatial_pix=3, error=error)
    np.testing.assert_allclose(out["err"], 3 * np.sqrt(2), rtol=1e-6)


def test_error_is_nan_without_input_error():
    out = extract_ifs_slicer(IMAGE, FIRST_ROW, WAVE, Nspatial_pix=3)
    assert np.all(np.isnan(out["err"]))


def test_columns_without_light_are_left_out():
    """The second slice has light on columns 5 to 9 only."""
    first_row = FIRST_ROW.copy()
    first_row[1, :5] = np.nan
    first_row[1, 10:] = np.nan
    out = extract_ifs_slicer(IMAGE, first_row, WAVE, Nspatial_pix=3)
    np.testing.assert_array_equal(out["flux"][:5, 0, 1], IMAGE[9, 5:10] + IMAGE[10, 5:10])
    np.testing.assert_array_equal(out["wave"][:5, 0, 1], WAVE_1D[5:10])
    assert np.all(np.isnan(out["flux"][5:, :, 1]))


def test_spatial_pixels_off_the_detector_are_nan():
    """The first spatial pixel is half off the bottom, and the last one is off the top."""
    out = extract_ifs_slicer(IMAGE, np.full((1, NCOLS), -1.0), Nspatial_pix=9)
    assert np.all(np.isnan(out["flux"][:, [0, 8], 0]))
    np.testing.assert_array_equal(out["flux"][:, 1, 0], IMAGE[1] + IMAGE[2])


def test_saved_cube(tmp_path):
    path = str(tmp_path / "cube.fits")
    error = IMAGE + 1
    out = extract_ifs_slicer(
        IMAGE,
        FIRST_ROW,
        WAVE,
        Nspatial_pix=3,
        error=error,
        output_path=path,
    )
    np.testing.assert_array_equal(out["wave"][:, 0, 0], WAVE_1D)
    np.testing.assert_array_equal(fits.getdata(path, "FLUX"), out["flux"])
    np.testing.assert_array_equal(fits.getdata(path, "ERR"), out["err"])
    # The saved wavelengths keep their full precision
    np.testing.assert_array_equal(fits.getdata(path, "WAVE"), out["wave"])


def test_extraction_without_wavelengths():
    out = extract_ifs_slicer(IMAGE, FIRST_ROW, Nspatial_pix=3)
    expected = extract_ifs_slicer(IMAGE, FIRST_ROW, WAVE, Nspatial_pix=3)
    np.testing.assert_array_equal(out["flux"], expected["flux"])
    assert out["wave"] is None
    with pytest.raises(ValueError, match="wave"):
        extract_ifs_slicer(IMAGE, FIRST_ROW, Nspatial_pix=3, output_wavesol=WAVE_1D)


def test_resampling_conserves_flux():
    out = extract_ifs_slicer(
        np.ones((NROWS, NCOLS)),
        FIRST_ROW,
        WAVE,
        Nspatial_pix=3,
        output_wavesol=WAVE_1D[2:-2:2],
    )
    # Every output bin is two detector columns wide, with a flux of 2 in each
    np.testing.assert_allclose(out["flux"], 4, rtol=1e-6)
