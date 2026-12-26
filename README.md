# spat

spat is the Python version of the *R* [terra package](https://github.com/rspatial/terra).

Note that this is an alpha (very early) version!

Please try it, and report any bugs you find or suggestions you may have.


---

## Requirements

| Dependency | Minimum version |
|---|---|
| Python | 3.9 |
| CMake | 3.18 |
| C++ compiler | C++17 (MSVC 2019+, GCC 9+, Clang 10+) |
| GDAL | 3.0 |
| GEOS | 3.8 |
| PROJ | 6.0 |
| pybind11 | 2.12 |
| scikit-build-core | 0.9 |
| numpy | 1.20 |
| pandas | 1.3 |
| matplotlib | 3.7 (for plotting) |
| netCDF4 | (only for `write_cdf`) |
| patsy | (only for `regress` with a formula) |

---

## Windows installation

To install from source on Windows use (WSL)[https://learn.microsoft.com/en-us/windows/wsl/about].

## Linux installation

```bash
# Debian / Ubuntu
sudo apt-get install -y libgdal-dev libgeos-dev libproj-dev cmake

# Fedora / RHEL
sudo dnf install -y gdal-devel geos-devel proj-devel cmake

cd /path/to/spat
python3 -m venv .venv
source .venv/bin/activate
pip install scikit-build-core pybind11 numpy pandas matplotlib
pip install -e .
```

---

## macOS installation

```bash
brew install gdal geos proj cmake

cd /path/to/spat
python3 -m venv .venv
source .venv/bin/activate
pip install scikit-build-core pybind11 numpy pandas matplotlib
pip install -e .
```

---

## Usage

```python
import spat
import matplotlib.pyplot as plt

# Create / read a raster
f = "https://github.com/rspatial/terra/raw/refs/heads/master/inst/ex/elev.tif"
r = spat.rast(f)
e = spat.ext(6, 6.4, 49.5, 50)
x = r.crop(e)

# Inspect
print(r)
r.nrow, r.ncol, r.names, r.crs

# Plot
r.plot()
plt.show()

# Work with extents
e = spat.ext(-180, 180, -90, 90)
print(e)

# Arithmetic operators
r2 = r * 2
r3 = r + r2
mask = r > 500

# Vector
ff = "https://github.com/rspatial/terra/raw/refs/heads/master/inst/ex/lux.shp"
v = spat.vect(ff)
v
r.extract(v, fun="mean", na_rm=True)
```

spat has the same functionality, names and default values as R terra, but it
uses methods (`r.crop(e)`, not `crop(r, e)`), snake_case names, properties for
simple attributes (`r.nrow`), and it starts counting at zero. See
[From R terra to spat](docs/r-to-python.md).

---

## License

GPL-3.0-or-later
