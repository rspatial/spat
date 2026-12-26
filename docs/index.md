# spat

**spat** is a Python interface to the [terra](https://github.com/rspatial/terra)
geospatial C++ library. It exposes the same core classes as the R package
(`SpatRaster`, `SpatVector`, `SpatExtent`, …). Their methods have the same names
(in snake_case), arguments and default values as in R `terra`.

```python
import spat

r = spat.rast("elev.tif")
e = spat.ext(0, 1, 0, 1)
r2 = r.crop(e)
r2.nrow, r2.names
```

```{toctree}
:maxdepth: 2
:caption: User guide

getting-started
r-to-python
user-guide/index
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
```

```{toctree}
:maxdepth: 1
:caption: Project

GitHub repository <https://github.com/rspatial/spat>
```

## Indices

- {ref}`genindex`
- {ref}`modindex`
- {ref}`search`
