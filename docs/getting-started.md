# Getting started

## Installation

`tappa` is a compiled extension that links against GDAL, GEOS, and PROJ. The
simplest way to get a working build depends on your platform.

### Windows (prebuilt wheels)

```
pip install tappa
```

Wheels are published on PyPI for CPython 3.9 – 3.14 on Windows x64. The wheels
bundle the native GDAL / GEOS / PROJ DLLs (built with vcpkg via `delvewheel`),
so no extra system libraries are required.

### Linux / macOS (build from source)

You need GDAL ≥ 3.4, GEOS ≥ 3.5, and PROJ ≥ 6, plus their development headers.

::::{tab-set}

:::{tab-item} Debian / Ubuntu
```bash
sudo apt-get install \
    libgdal-dev libgeos-dev libproj-dev \
    cmake pkg-config build-essential

pip install tappa
```
:::

:::{tab-item} conda / mamba
```bash
mamba install -c conda-forge gdal geos proj cmake pkg-config
pip install tappa
```
:::

:::{tab-item} Homebrew (macOS)
```bash
brew install gdal geos proj cmake pkg-config
pip install tappa
```
:::

::::

For a development checkout:

```bash
git clone https://github.com/rspatial/tappa
cd tappa
pip install -e .[plot]
```

## Hello world

```python
import tappa as pt

# Read a raster from disk
r = pt.rast("path/to/elevation.tif")
print(r)

# Crop to an extent and write the result
e  = pt.ext(640000, 660000, 4170000, 4190000)
r2 = r.crop(e)
r2.write("elevation_cropped.tif")
```

## Methods and properties

Everything you can do with an object is a method of that object. Methods return
a new object, so they can be chained:

```python
x = r.crop(e).aggregate(2, "mean")
```

Simple attributes are properties. Assign to a property to change the object:

```python
r.nrow
r.names
r.names = ["elevation"]
```

Rows, columns, cells, layers and geometries are counted from zero. If you are
used to R `terra`, see [From R terra to tappa](r-to-python.md).
