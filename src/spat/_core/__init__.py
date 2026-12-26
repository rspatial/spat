"""
Private implementation of spat.

The functions in this package take and return the C++ objects defined in
``spat._terra``. The public classes (``spat.SpatRaster``, ...) hold such an
object in ``._ptr`` and call these functions; see ``spat/_wrap.py``.
"""
