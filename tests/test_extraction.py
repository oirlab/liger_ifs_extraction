"""Tests of the extraction on small made-up detectors, where the answer is known exactly."""

from astropy.io import fits
import numpy as np
import pytest

from liger_ifs_extraction import (
    extract_columns,
    extract_ifs_lenslet,
    extract_ifs_slicer,
    load_rectmat,
    make_rectmat_dtype,
    rebin_spectrum,
    resample_to_common_grid,
    save_rectmat_to_fits,
)
from liger_ifs_extraction.lenslet import extract_ifs_lenslet as lenslet_extractor
from liger_ifs_extraction.resampling import rebin_spectrum as spectrum_rebin
from liger_ifs_extraction.resampling import resample_to_common_grid as cube_resample
from liger_ifs_extraction.slicer import extract_ifs_slicer as slicer_extractor


NROWS, NCOLS = 12, 20
WEIGHTS = np.array([0.2, 0.6, 0.2], dtype=np.float32)
WAVE = np.linspace(2.0, 2.1, NCOLS)
HEADER = {"NSPATY": 1, "NSPATX": 3}


def _make_rectmat(row_starts, weights):
    """Makes a table with one spectrum per entry of `row_starts`, on every column."""
    rectmat = np.zeros(NCOLS * len(row_starts), dtype=make_rectmat_dtype(len(weights)))
    rectmat["COL"] = np.repeat(np.arange(NCOLS), len(row_starts))
    rectmat["ROW_START"] = np.tile(row_starts, NCOLS)
    rectmat["SPATIAL_X"] = np.tile(np.arange(len(row_starts)), NCOLS)
    rectmat["WAVE"] = WAVE[rectmat["COL"]]
    rectmat["WEIGHTS"] = weights
    return rectmat


def _make_image(rectmat, flux):
    """Makes the detector image of `flux`, one value per table row."""
    image = np.zeros((NROWS, NCOLS))
    for row, f in zip(rectmat, flux):
        rows = row["ROW_START"] + np.arange(len(row["WEIGHTS"]))
        image[rows, row["COL"]] += f * row["WEIGHTS"]
    return image


@pytest.fixture
def lenslet():
    """Two overlapping spectra (rows 1-3 and 3-5) and an isolated one (rows 8-10)."""
    rectmat = _make_rectmat([1, 3, 8], WEIGHTS)
    flux = np.random.default_rng(0).uniform(1, 10, len(rectmat))
    return rectmat, flux, _make_image(rectmat, flux)


def test_overlapping_spectra_are_separated(lenslet):
    rectmat, flux, image = lenslet
    flux_out, err_out = extract_columns(image, rectmat, verbose=False)
    np.testing.assert_allclose(flux_out, flux, rtol=1e-6)
    assert np.all(np.isnan(err_out))


def test_error_of_isolated_spectrum(lenslet):
    rectmat, flux, image = lenslet
    flux_out, err_out = extract_columns(image, rectmat, np.full(image.shape, 2.0), verbose=False)
    np.testing.assert_allclose(flux_out, flux, rtol=1e-6)
    isolated = rectmat["SPATIAL_X"] == 2
    np.testing.assert_allclose(err_out[isolated], 2 / np.sqrt(np.sum(WEIGHTS**2)), rtol=1e-6)


def test_extract_ifs_lenslet(lenslet, tmp_path):
    rectmat, flux, image = lenslet
    path, cube_path = str(tmp_path / "rectmat.fits"), str(tmp_path / "cube.fits")
    save_rectmat_to_fits(rectmat, HEADER, path)
    out = extract_ifs_lenslet(image, path, output_path=cube_path)
    np.testing.assert_allclose(out["flux"][:, 0, :], flux.reshape(NCOLS, 3), rtol=1e-6)
    np.testing.assert_array_equal(out["wave"][:, 0, 0], WAVE)
    # The saved wavelengths keep their full precision
    np.testing.assert_array_equal(fits.getdata(cube_path, "WAVE")[:, 0, 0], WAVE)


def test_extract_ifs_slicer(tmp_path):
    rectmat = _make_rectmat([4, 5, 6], np.ones(1))
    path = str(tmp_path / "rectmat.fits")
    save_rectmat_to_fits(rectmat, HEADER, path)
    image = np.arange(NROWS * NCOLS, dtype=np.float32).reshape(NROWS, NCOLS)
    out = extract_ifs_slicer(image, path, error=image + 1)
    np.testing.assert_array_equal(out["flux"][:, 0, :], image[4:7].T)
    np.testing.assert_array_equal(out["err"][:, 0, :], image[4:7].T + 1)


@pytest.mark.parametrize("extractor", [extract_ifs_lenslet, extract_ifs_slicer])
def test_resampling_conserves_flux(tmp_path, extractor):
    rectmat = _make_rectmat([4], np.ones(1))
    path = str(tmp_path / "rectmat.fits")
    save_rectmat_to_fits(rectmat, {"NSPATY": 1, "NSPATX": 1}, path)
    wave_out = WAVE[2:-2:2]
    out = extractor(np.ones((NROWS, NCOLS)), path, output_wavesol=wave_out)
    # Every output bin is two detector columns wide, with a flux of 1 in each
    np.testing.assert_allclose(out["flux"][:, 0, 0], 2, rtol=1e-6)


def test_public_imports_match_reorganized_modules():
    assert extract_ifs_lenslet is lenslet_extractor
    assert extract_ifs_slicer is slicer_extractor
    assert rebin_spectrum is spectrum_rebin
    assert resample_to_common_grid is cube_resample


@pytest.mark.parametrize("weights", [WEIGHTS, np.ones(1)])
def test_rectmat_file_round_trip(weights, tmp_path):
    rectmat = _make_rectmat([1, 3, 8], weights)
    path = str(tmp_path / "rectmat.fits")
    save_rectmat_to_fits(rectmat, HEADER, path)
    loaded, header = load_rectmat(path)
    assert loaded.dtype == rectmat.dtype
    np.testing.assert_array_equal(loaded, rectmat)
    assert header["NSPATX"] == 3
