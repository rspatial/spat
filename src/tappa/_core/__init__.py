"""
Private implementation of tappa.

The functions in this package take and return the C++ objects defined in
``tappa._terra``. The public classes (``tappa.SpatRaster``, ...) hold such an
object in ``._ptr`` and call these functions; see ``tappa/_wrap.py``.
"""
