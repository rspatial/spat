# spat

`spat` is an *Python* module for spatial data analysis. It has methods for spatial data analysis with vector (points, lines, polygons) and raster (grid) data. Methods for vector data include geometric operations such as intersect and buffer. Raster methods include local, focal, global, zonal and geometric operations. The predict and interpolate methods facilitate the use of regression type (interpolation, machine learning) models for spatial prediction, including with satellite remote sensing data. Processing of very large files is supported. 

There are tutorials at [rspatial.org](https://rspatial.org/spat/index.html). It is the *Python* version of the *R* [terra package](https://github.com/rspatial/terra).

Note that this is an beta (early) version!

Please try it, and report any bugs you find or suggestions you may have.


---

## Installation

### Windows

```
pip install spat
```

This installs a ready-made package for 64-bit Python 3.9 to 3.14. It includes GDAL,
GEOS and PROJ; you do not need to install these, or a compiler. It cannot read HDF4 files.

### Linux and macOS

There are no ready-made packages for Linux and macOS. `pip` compiles spat from source,
and that takes a while. You first need to install GDAL, GEOS and PROJ, and a C++ compiler:

```bash
# Debian / Ubuntu
sudo apt-get install -y build-essential cmake pkg-config libgdal-dev libgeos-dev libproj-dev

# Fedora / RHEL
sudo dnf install -y gcc-c++ make cmake pkgconf gdal-devel geos-devel proj-devel

# macOS (Homebrew)
xcode-select --install
brew install cmake pkg-config gdal geos proj
```

You can then install spat, preferably in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install spat
```

### Optional packages

Some methods need another package. You can install these together with spat:

| Install with | Adds | Needed for |
|---|---|---|
| `pip install "spat[plot]"` | matplotlib | making maps and other plots |
| `pip install "spat[netcdf]"` | netCDF4 | `write_cdf` |
| `pip install "spat[formula]"` | patsy | `regress` with a formula |

### Development version

On Linux and macOS, with the libraries mentioned above:

```bash
pip install git+https://github.com/rspatial/spat
```

or, to work on the code:

```bash
git clone https://github.com/rspatial/spat
cd spat
pip install -e ".[plot]"
```

### Requirements

To use spat you need Python (>= 3.9), numpy (>= 1.20) and pandas (>= 1.3). `pip` installs numpy and pandas.

To compile it, you also need:

| Dependency | Minimum version |
|---|---|
| C++ compiler | C++17 (MSVC 2019+, GCC 9+, Clang 10+) |
| CMake | 3.18 |
| GDAL | 3.0 |
| GEOS | 3.8 |
| PROJ | 6.0 |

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
[From R terra to spat](https://github.com/rspatial/spat/blob/main/docs/r-to-python.md).

---

## License

GPL-3.0-or-later
