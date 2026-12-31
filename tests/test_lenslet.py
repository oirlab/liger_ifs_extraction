"""Tests of the lenslet extraction on a small made-up detector, where the answer is known exactly."""

from astropy.io import fits
import numpy as np
import pytest

from liger_ifs_extraction import (
    extract_columns,
    extract_ifs_lenslet,
    make_rectmat_dtype,
    save_rectmat_to_fits,
)


NROWS, NCOLS = 12, 20
WEIGHTS = np.array([0.2, 0.6, 0.2], dtype=np.float32)
WAVE = np.linspace(2.0, 2.1, NCOLS)
ROW_STARTS = [1, 3, 8]
HEADER = {"NSPATY": 1, "NSPATX": 3}


@pytest.fixture
def lenslet():
    """Two overlapping spectra (rows 1-3 and 3-5) and an isolated one (rows 8-10)."""
    rectmat = np.zeros(NCOLS * 3, dtype=make_rectmat_dtype(len(WEIGHTS)))
    rectmat["COL"] = np.repeat(np.arange(NCOLS), 3)
    rectmat["ROW_START"] = np.tile(ROW_STARTS, NCOLS)
    rectmat["SPATIAL_X"] = np.tile(np.arange(3), NCOLS)
    rectmat["WAVE"] = WAVE[rectmat["COL"]]
    rectmat["WEIGHTS"] = WEIGHTS
    flux = np.random.default_rng(0).uniform(1, 10, len(rectmat))
    return rectmat, flux, _make_image(rectmat, flux)


def _make_image(rectmat, flux):
    """Makes the detector image of `flux`, one value per table row."""
    image = np.zeros((NROWS, NCOLS))
    for row, f in zip(rectmat, flux):
        rows = row["ROW_START"] + np.arange(len(WEIGHTS))
        image[rows, row["COL"]] += f * row["WEIGHTS"]
    return image


def test_overlapping_spectra_are_separated(lenslet):
    rectmat, flux, image = lenslet
    flux_out, err_out = extract_columns(image, rectmat, verbose=False)
    np.testing.assert_allclose(flux_out, flux, rtol=1e-6)
    assert np.all(np.isnan(err_out))


def test_error_of_isolated_spectrum(lenslet, tmp_path):
    rectmat, flux, image = lenslet
    path = str(tmp_path / "rectmat.fits")
    save_rectmat_to_fits(rectmat, HEADER, path)
    out = extract_ifs_lenslet(image, path, error=np.full(image.shape, 2.0))
    np.testing.assert_allclose(out["flux"][:, 0, :], flux.reshape(NCOLS, 3), rtol=1e-6)
    np.testing.assert_allclose(out["err"][:, 0, 2], 2 / np.sqrt(np.sum(WEIGHTS**2)), rtol=1e-6)


def test_extracted_and_saved_cube(lenslet, tmp_path):
    rectmat, flux, image = lenslet
    path, cube_path = str(tmp_path / "rectmat.fits"), str(tmp_path / "cube.fits")
    save_rectmat_to_fits(rectmat, HEADER, path)
    out = extract_ifs_lenslet(image, path, output_path=cube_path)
    np.testing.assert_allclose(out["flux"][:, 0, :], flux.reshape(NCOLS, 3), rtol=1e-6)
    np.testing.assert_array_equal(out["wave"][:, 0, 0], WAVE)
    np.testing.assert_array_equal(fits.getdata(cube_path, "FLUX"), out["flux"])
    # The saved wavelengths keep their full precision
    np.testing.assert_array_equal(fits.getdata(cube_path, "WAVE"), out["wave"])


def test_extraction_without_wavelengths(lenslet, tmp_path):
    rectmat, flux, image = lenslet
    no_wave = np.empty(len(rectmat), dtype=make_rectmat_dtype(len(WEIGHTS), has_wave=False))
    for name in no_wave.dtype.names:
        no_wave[name] = rectmat[name]
    path, cube_path = str(tmp_path / "rectmat.fits"), str(tmp_path / "cube.fits")
    save_rectmat_to_fits(no_wave, HEADER, path)
    out = extract_ifs_lenslet(image, path, output_path=cube_path)
    np.testing.assert_allclose(out["flux"][:, 0, :], flux.reshape(NCOLS, 3), rtol=1e-6)
    assert out["wave"] is None
    with fits.open(cube_path) as hdul:
        assert [hdu.name for hdu in hdul] == ["PRIMARY", "FLUX", "ERR"]
    with pytest.raises(ValueError, match="WAVE"):
        extract_ifs_lenslet(image, path, output_wavesol=WAVE)


def test_resampling_conserves_flux(lenslet, tmp_path):
    rectmat, _, _ = lenslet
    path = str(tmp_path / "rectmat.fits")
    save_rectmat_to_fits(rectmat, HEADER, path)
    image = _make_image(rectmat, np.ones(len(rectmat)))
    out = extract_ifs_lenslet(image, path, output_wavesol=WAVE[2:-2:2])
    # Every output bin is two detector columns wide, with a flux of 1 in each
    np.testing.assert_allclose(out["flux"], 2, rtol=1e-6)
