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
spectrum at every detector column, its wavelength and the detector pixels it illuminates.

```python
from liger_ifs_extraction import extract_ifs_lenslet, extract_ifs_slicer

out = extract_ifs_lenslet(data, rectmat_path, error=error, output_wavesol=wave_out)
out = extract_ifs_slicer(data, rectmat_path, error=error, output_wavesol=wave_out)
```

`out` contains the `"wave"`, `"flux"` and `"err"` arrays. Without `output_wavesol`, every spectrum
keeps its own wavelengths.

For simulated frames, [LigerSim](https://github.com/oirlab/LigerSim) makes the rectification matrix
files with `make_rectmat` (lenslet) and `make_rectmat_slicer` (slicer). See `make_rectmat_dtype` for
the table columns.

## Tests

```bash
pytest
```
