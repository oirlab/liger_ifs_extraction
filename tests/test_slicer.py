"""Tests of the slicer extraction on a small made-up detector, where the answer is known exactly."""

from astropy.io import fits
import numpy as np
import pytest

from liger_ifs_extraction import (
    extract_ifs_slicer,
    load_rectmat,
    make_rectmat_dtype,
    save_rectmat_to_fits,
)


NROWS, NCOLS = 12, 20
WAVE = np.linspace(2.0, 2.1, NCOLS)
IMAGE = np.arange(NROWS * NCOLS, dtype=np.float32).reshape(NROWS, NCOLS)


@pytest.fixture
def rectmat_path(tmp_path):
    """Two slices of three spatial pixels each, on rows 1-3 and 6-8."""
    rectmat = np.zeros(NCOLS * 6, dtype=make_rectmat_dtype(1))
    rectmat["COL"] = np.repeat(np.arange(NCOLS), 6)
    rectmat["ROW_START"] = np.tile([1, 2, 3, 6, 7, 8], NCOLS)
    rectmat["SPATIAL_Y"] = np.tile([0, 1, 2, 0, 1, 2], NCOLS)
    rectmat["SPATIAL_X"] = np.tile([0, 0, 0, 1, 1, 1], NCOLS)
    rectmat["WAVE"] = WAVE[rectmat["COL"]]
    rectmat["WEIGHTS"] = 1
    path = str(tmp_path / "rectmat.fits")
    save_rectmat_to_fits(rectmat, {"NSPATY": 3, "NSPATX": 2}, path)
    return path


def test_pixels_go_to_their_slice(rectmat_path):
    out = extract_ifs_slicer(IMAGE, rectmat_path, error=IMAGE + 1)
    np.testing.assert_array_equal(out["flux"][:, :, 0], IMAGE[1:4].T)
    np.testing.assert_array_equal(out["flux"][:, :, 1], IMAGE[6:9].T)
    np.testing.assert_array_equal(out["err"], out["flux"] + 1)


def test_error_is_nan_without_input_error(rectmat_path):
    out = extract_ifs_slicer(IMAGE, rectmat_path)
    assert np.all(np.isnan(out["err"]))


def test_saved_cube(rectmat_path, tmp_path):
    cube_path = str(tmp_path / "cube.fits")
    out = extract_ifs_slicer(IMAGE, rectmat_path, error=IMAGE + 1, output_path=cube_path)
    np.testing.assert_array_equal(out["wave"][:, 0, 0], WAVE)
    np.testing.assert_array_equal(fits.getdata(cube_path, "FLUX"), out["flux"])
    np.testing.assert_array_equal(fits.getdata(cube_path, "ERR"), out["err"])
    # The saved wavelengths keep their full precision
    np.testing.assert_array_equal(fits.getdata(cube_path, "WAVE"), out["wave"])


def test_extraction_without_wavelengths(rectmat_path, tmp_path):
    rectmat, _ = load_rectmat(rectmat_path)
    no_wave = np.empty(len(rectmat), dtype=make_rectmat_dtype(1, has_wave=False))
    for name in no_wave.dtype.names:
        no_wave[name] = rectmat[name]
    path = str(tmp_path / "no_wave.fits")
    save_rectmat_to_fits(no_wave, {"NSPATY": 3, "NSPATX": 2}, path)
    out = extract_ifs_slicer(IMAGE, path)
    np.testing.assert_array_equal(out["flux"], extract_ifs_slicer(IMAGE, rectmat_path)["flux"])
    assert out["wave"] is None
    with pytest.raises(ValueError, match="WAVE"):
        extract_ifs_slicer(IMAGE, path, output_wavesol=WAVE)


def test_resampling_conserves_flux(rectmat_path):
    out = extract_ifs_slicer(np.ones((NROWS, NCOLS)), rectmat_path, output_wavesol=WAVE[2:-2:2])
    # Every output bin is two detector columns wide, with a flux of 1 in each
    np.testing.assert_allclose(out["flux"], 2, rtol=1e-6)
