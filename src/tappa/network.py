"""SpatNetwork"""
from __future__ import annotations

import os
import shutil
from typing import Any, List, Optional, Sequence, Union

import numpy as np

from ._core._helpers import character_crs, messages
from ._terra import SpatNetwork as _CppNetwork
from ._wrap import SpatObject, prop, public, wrap


def _set_weights(x, value):
    if value is None:
        x.clearWeights()
    else:
        v = [float(i) for i in value]
        if len(v) != x.nedges():
            raise ValueError("there must be one weight for each edge")
        x.setWeights(v)
    messages(x, "net_weights")


@public(_CppNetwork)
class SpatNetwork(SpatObject):
    """
    A network of nodes that are connected by edges (lines), such as roads or
    rivers. Use :func:`tappa.netw` to create one.

    Nodes and edges are numbered from 0.
    """

    __slots__ = ()

    def __init__(self, x: Any = None, **kwargs: Any) -> None:
        self._ptr = netw(x, **kwargs)._ptr if x is not None else _CppNetwork()

    net_nnodes = prop(lambda x: int(x.nnodes()), doc="The number of nodes.")
    net_nedges = prop(lambda x: int(x.nedges()), doc="The number of edges.")
    net_directed = prop(lambda x: bool(x.isDirected()),
                        doc="Can edges only be traveled in one direction?")
    net_weights = prop(
        lambda x: np.array(x.getWeights(), dtype=float) if x.isWeighted() else None, _set_weights,
        doc="The weight (cost) of each edge, or None if the network is not weighted.")
    extent = prop(lambda x: x.extent, doc="The spatial extent (SpatExtent).")
    crs = prop(lambda x: x.get_crs("wkt"), doc="The coordinate reference system (WKT).")

    def net_nodes(self) -> Any:
        """
        Get the nodes.

        Returns
        -------
        SpatVector
            Points
        """
        return wrap(messages(self._ptr.as_nodes(), "net_nodes"))

    def net_edges(self) -> Any:
        """
        Get the edges.

        Returns
        -------
        SpatVector
            Lines, with attributes "from_node", "to_node", "source_id" (the
            number of the original geometry; -1 if there is none), "length", and
            others.
        """
        return wrap(messages(self._ptr.as_edges(), "net_edges"))

    def shortest_path(self, from_: Any, to: Any) -> Any:
        """
        Find the shortest path between pairs of nodes.

        Parameters
        ----------
        from_, to : int or sequence of int
            The (0-based) numbers of the nodes. If one of these is a single
            number it is used for all values of the other.

        Returns
        -------
        SpatVector
            Lines, with attributes "from", "to", and "distance" (the sum of the
            weights). If there is no path, the distance is missing and the
            geometry is empty.
        """
        a = [int(i) for i in np.atleast_1d(from_)]
        b = [int(i) for i in np.atleast_1d(to)]
        n = self.net_nnodes
        if not a or not b or min(a + b) < 0 or max(a + b) >= n:
            raise IndexError(f"[shortest_path] node numbers must be between 0 and {n - 1}")
        if len(a) != len(b) and 1 not in (len(a), len(b)):
            raise ValueError("[shortest_path] from_ and to must have the same length")
        return wrap(messages(self._ptr.shortest_paths(a, b), "shortest_path"))

    def plot(self, nodes: bool = True, col: str = "black", node_col: str = "red", cex: float = 1,
             ax: Any = None, **kwargs: Any) -> Any:
        """
        Plot the network.

        Parameters
        ----------
        nodes : bool
            Plot the nodes.
        col, node_col : str
            The color of the edges and nodes.
        cex : float
            The size of the nodes.
        ax : matplotlib Axes, optional
        **kwargs
            Additional arguments for :meth:`tappa.SpatVector.plot`

        Returns
        -------
        matplotlib Axes
        """
        ax = self.net_edges().plot(col=col, ax=ax, **kwargs)
        if nodes:
            self.net_nodes().points(ax=ax, col=node_col, cex=cex)
        return ax

    def write_network(self, filename: str, filetype: str = "GNMFile", overwrite: bool = False,
                      options: Sequence[str] = ()) -> None:
        """
        Write the network to disk, with the GDAL "Geographic Network Model".

        Parameters
        ----------
        filename : str
            The name of a directory (or database) to create.
        filetype : str
            "GNMFile" or "GNMDatabase".
        overwrite : bool
        options : sequence of str
            Options such as "FORMAT=ESRI Shapefile".
        """
        filename = os.path.expanduser(filename)
        if filetype not in ("GNMFile", "GNMDatabase"):
            raise ValueError("[write_network] filetype must be 'GNMFile' or 'GNMDatabase'")
        if os.path.exists(filename):
            if not overwrite:
                raise FileExistsError(f"[write_network] {filename} exists")
            # do not delete something that is not a network
            if not os.path.isdir(filename) or not any(
                    f.startswith("_gnm") for f in os.listdir(filename)):
                raise ValueError(f"[write_network] {filename} is not a network; not overwriting it")
            shutil.rmtree(filename)
        self._ptr.write_gnm(filename, filetype, list(options))
        messages(self._ptr, "write_network")


def netw(
    x: Any = None, snap: float = 0, merge: bool = True, directed: bool = False,
    weights: Union[bool, str, Sequence[float]] = True, *, edges: Any = None,
    crs: Optional[str] = None,
) -> SpatNetwork:
    """
    Create a :class:`SpatNetwork`.

    Parameters
    ----------
    x : SpatVector, str, array, or networkx graph
        Lines; or the name of a file (directory) created with
        ``write_network``; or a matrix with the coordinates of the nodes (use
        with *edges*); or a graph with node attributes "x" and "y".
    snap : float
        Nodes that are closer than this distance are combined.
    merge : bool
        Merge lines that are connected at nodes with only two edges.
    directed : bool
        Can edges only be traveled in the direction of the lines?
    weights : bool, str, or sequence of float
        Use ``True`` for the length of the edges; the name of a numeric
        attribute of *x*; or a value for each edge.
    edges : array, optional
        Matrix with two columns: the (0-based) numbers of the nodes at both ends
        of each edge. Only if *x* is a matrix.
    crs : str, optional
        The coordinate reference system, if *x* is a matrix or graph.

    Returns
    -------
    SpatNetwork
    """
    from .vector import SpatVector

    out = _CppNetwork()
    if x is None:
        return wrap(out)
    if isinstance(x, str):
        f = os.path.expanduser(x)
        if not os.path.exists(f):
            raise FileNotFoundError(f"[netw] {x} does not exist")
        out.read_gnm(f)
        return wrap(messages(out, "netw"))

    if isinstance(x, SpatVector):
        if not x.is_lines:
            raise ValueError("[netw] the SpatVector must have lines")
        name = weights if isinstance(weights, str) else None
        if name is not None and name not in x.names:
            raise ValueError(f"[netw] {name!r} is not an attribute")
        flag = bool(weights) if isinstance(weights, (bool, np.bool_)) else name is not None
        out = messages(x._ptr.as_network(float(snap), bool(merge), bool(directed), flag), "netw")
        n = wrap(out)
        if name is not None:
            e = n.net_edges()
            src = np.asarray(e["source_id"], dtype=float)
            w = np.asarray(e["length"], dtype=float).copy()
            ok = src >= 0
            w[ok] = np.asarray(x[name], dtype=float)[src[ok].astype(int)]
            n.net_weights = w
        elif not isinstance(weights, (bool, np.bool_)):
            n.net_weights = weights
        return n

    w: List[float] = []
    if hasattr(x, "nodes") and hasattr(x, "edges"):  # networkx
        ids = {k: i for i, k in enumerate(x.nodes)}
        xy = np.array([[x.nodes[k]["x"], x.nodes[k]["y"]] for k in x.nodes], dtype=float)
        el = [(ids[a], ids[b], d) for a, b, d in x.edges(data=True)]
        edges = np.array([[a, b] for a, b, _ in el], dtype=int).reshape(-1, 2)
        if el and all("weight" in d for _, _, d in el):
            w = [float(d["weight"]) for _, _, d in el]
        directed = bool(x.is_directed())
        crs = crs if crs is not None else x.graph.get("crs")
    else:
        if edges is None:
            raise ValueError("[netw] argument 'edges' is missing")
        xy, edges = np.asarray(x, dtype=float), np.asarray(edges, dtype=int).reshape(-1, 2)
        if not isinstance(weights, (bool, np.bool_, str)):
            w = [float(i) for i in weights]
    if crs:
        out.set_crs(character_crs(crs, "netw"))
    out.buildFromComponents(xy[:, 0].tolist(), xy[:, 1].tolist(), edges[:, 0].tolist(),
                            edges[:, 1].tolist(), w, bool(directed))
    return wrap(messages(out, "netw"))
