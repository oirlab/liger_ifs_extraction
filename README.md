# liger_ifs_extraction

Spectral extraction for the IFS of the Liger instrument at W. M. Keck Observatory.

## Install

```bash
git clone https://github.com/oirlab/liger_ifs_extraction.git
cd liger_ifs_extraction
uv pip install -e ".[test]"
```

## Usage

Extraction needs a raw detector frame and a rectification matrix file. The file lists, for every
spectrum at every detector column, the detector pixels it illuminates and, optionally, its wavelength.

```python
from liger_ifs_extraction import extract_ifs_lenslet, extract_ifs_slicer

out = extract_ifs_lenslet(data, rectmat_path, error=error, output_wavesol=wave_out)
out = extract_ifs_slicer(data, rectmat_path, error=error, output_wavesol=wave_out)
```

`out` contains the `"wave"`, `"flux"` and `"err"` arrays. Without `output_wavesol`, every spectrum
keeps its own wavelengths.

The `WAVE` column of the rectification matrix is optional, so spectra can be extracted before their
wavelengths are measured. Without it, `out["wave"]` is `None` and `output_wavesol` cannot be used.
Make such a table with `make_rectmat_dtype(Nrows, has_wave=False)`.

The extraction functions live in `liger_ifs_extraction.lenslet` and
`liger_ifs_extraction.slicer`; spectrum and cube resampling functions live in
`liger_ifs_extraction.resampling`. The package-level imports shown above remain available.
Direct imports from the former `extract`, `extract_slicer`, and `resample` modules should
be updated to the new module names.

For simulated frames, [LigerSim](https://github.com/oirlab/LigerSim) makes the rectification matrix
files with `make_rectmat` (lenslet) and `make_rectmat_slicer` (slicer). See `make_rectmat_dtype` for
the table columns.

## Tests

```bash
pytest
```
