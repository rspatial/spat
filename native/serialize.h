// serialize.h — SpatRaster, SpatVector, etc. to bytes and back, for pickle.
//
// The same function describes an object for writing (class Writer) and reading
// (class Reader), such that these cannot get out of sync. Rasters are stored
// with their cell values if these are in memory; and with the names of the files
// if they are not.
//
// Increase FORMAT if the order or the type of the stored fields changes. If a
// field is added to a class in terra, add it here if it is needed to get the
// same object back.

#ifndef SPAT_PY_SERIALIZE_GUARD
#define SPAT_PY_SERIALIZE_GUARD

#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// include spatRasterMultiple.h (it does not have a guard) and spatNetwork.h first

namespace serialize {

static const uint32_t FORMAT = 1;

// numbers have the same size on all platforms ("long" and "size_t" do not)
template <class T> struct stored {
	typedef typename std::conditional<std::is_floating_point<T>::value, double,
		typename std::conditional<sizeof(T) == 1, T, int64_t>::type>::type type;
};
template <> struct stored<bool> { typedef uint8_t type; };


class Writer {
	public:
		static const bool reading = false;
		std::string buf;
		// file names to replace (relative names by absolute names)
		std::map<std::string, std::string> files;

		void raw(const void *p, size_t n) { buf.append(static_cast<const char*>(p), n); }

		template <class T> static typename stored<T>::type convert(T v) {
			if (std::is_same<T, long>::value && (v == std::numeric_limits<T>::min())) {
				// the missing value
				return (typename stored<T>::type) std::numeric_limits<int64_t>::min();
			}
			return static_cast<typename stored<T>::type>(v);
		}
		template <class T> void number(T &v) {
			auto s = convert<T>(v);
			raw(&s, sizeof(s));
		}
		template <class T> void numbers(std::vector<T> &v) {
			uint64_t n = v.size();
			raw(&n, sizeof(n));
			if (std::is_same<T, typename stored<T>::type>::value) {
				if (n) raw(v.data(), n * sizeof(T));
			} else {
				for (T &i : v) number(i);
			}
		}
		size_t length(size_t n) {
			uint64_t s = n;
			raw(&s, sizeof(s));
			return n;
		}
		void text(std::string &v) {
			length(v.size());
			raw(v.data(), v.size());
		}
		void filename(std::string &v) {
			auto it = files.find(v);
			text(it == files.end() ? v : it->second);
		}
};


class Reader {
	public:
		static const bool reading = true;
		const char *p;
		size_t left;
		Reader(const char *data, size_t n) : p(data), left(n) {}

		void raw(void *out, size_t n) {
			if (n > left) throw std::runtime_error("cannot restore the object: the data are incomplete");
			std::memcpy(out, p, n);
			p += n;
			left -= n;
		}
		template <class T> void number(T &v) {
			typename stored<T>::type s;
			raw(&s, sizeof(s));
			if (std::is_same<T, long>::value &&
					(static_cast<int64_t>(s) == std::numeric_limits<int64_t>::min())) {
				v = std::numeric_limits<T>::min();
			} else {
				v = static_cast<T>(s);
			}
		}
		size_t length(size_t) {
			uint64_t s;
			raw(&s, sizeof(s));
			// each element has at least one byte
			if (s > left) throw std::runtime_error("cannot restore the object: the data are not valid");
			return s;
		}
		template <class T> void numbers(std::vector<T> &v) {
			size_t n = length(0);
			if (n > (left / sizeof(typename stored<T>::type))) {
				throw std::runtime_error("cannot restore the object: the data are not valid");
			}
			v.resize(n);
			if (std::is_same<T, typename stored<T>::type>::value) {
				if (n) raw(v.data(), n * sizeof(T));
			} else {
				for (T &i : v) number(i);
			}
		}
		void text(std::string &v) {
			size_t n = length(0);
			v.assign(p, n);
			p += n;
			left -= n;
		}
		void filename(std::string &v) { text(v); }
};


// ── building blocks ─────────────────────────────────────────────────────────

template <class A, class T>
typename std::enable_if<std::is_arithmetic<T>::value>::type io(A &a, T &v) { a.number(v); }

template <class A> void io(A &a, std::string &v) { a.text(v); }

// declared here because a vector can have any of these
template <class A> void io(A &a, SpatExtent &x);
template <class A> void io(A &a, SpatSRS &x);
template <class A> void io(A &a, SpatTime_v &x);
template <class A> void io(A &a, SpatFactor &x);
template <class A> void io(A &a, SpatDataFrame &x);
template <class A> void io(A &a, SpatCategories &x);
template <class A> void io(A &a, SpatHole &x);
template <class A> void io(A &a, SpatPart &x);
template <class A> void io(A &a, SpatGeom &x);
template <class A> void io(A &a, SpatVector &x);
template <class A> void io(A &a, SpatRasterSource &x);
template <class A> void io(A &a, SpatRaster &x);
template <class A, class K, class V> void io(A &a, std::map<K, V> &x);

template <class A> void io(A &a, std::vector<bool> &x) {
	size_t n = a.length(x.size());
	if (A::reading) x.resize(n);
	for (size_t i=0; i<n; i++) {
		bool b = x[i];
		a.number(b);
		x[i] = b;
	}
}

template <class A, class T>
typename std::enable_if<std::is_arithmetic<T>::value>::type io(A &a, std::vector<T> &x) {
	a.numbers(x);
}

template <class A, class T>
typename std::enable_if<!std::is_arithmetic<T>::value>::type io(A &a, std::vector<T> &x) {
	size_t n = a.length(x.size());
	if (A::reading) {
		x.clear();
		x.resize(n);
	}
	for (T &i : x) io(a, i);
}

template <class A, class K, class V> void io(A &a, std::map<K, V> &x) {
	size_t n = a.length(x.size());
	if (A::reading) {
		x.clear();
		for (size_t i=0; i<n; i++) {
			K k;
			io(a, k);
			io(a, x[k]);
		}
	} else {
		for (auto &i : x) {
			K k = i.first;
			io(a, k);
			io(a, i.second);
		}
	}
}

// several fields
template <class A> void all(A &) {}
template <class A, class T, class... R> void all(A &a, T &x, R&... rest) {
	io(a, x);
	all(a, rest...);
}


// ── the classes ─────────────────────────────────────────────────────────────

template <class A> void io(A &a, SpatExtent &x) { all(a, x.xmin, x.xmax, x.ymin, x.ymax); }

template <class A> void io(A &a, SpatSRS &x) { all(a, x.proj4, x.wkt); }

template <class A> void io(A &a, SpatTime_v &x) { all(a, x.x, x.zone, x.step); }

template <class A> void io(A &a, SpatFactor &x) { all(a, x.v, x.labels, x.ordered); }

template <class A> void io(A &a, SpatDataFrame &x) {
	all(a, x.names, x.itype, x.iplace, x.dv, x.iv, x.sv, x.bv, x.tv, x.fv);
}

template <class A> void io(A &a, SpatCategories &x) { all(a, x.d, x.index); }

template <class A> void io(A &a, SpatHole &x) { all(a, x.x, x.y, x.z, x.extent); }

template <class A> void io(A &a, SpatPart &x) { all(a, x.x, x.y, x.z, x.extent, x.holes); }

template <class A> void io(A &a, SpatGeom &x) {
	int g = x.gtype;
	io(a, g);
	x.gtype = static_cast<SpatGeomType>(g);
	all(a, x.extent, x.parts);
}

template <class A> void io(A &a, SpatVector &x) {
	all(a, x.geoms, x.extent, x.df, x.srs, x.is_proxy, x.read_query, x.read_extent);
	a.filename(x.source);
	all(a, x.source_layer, x.geom_count, x.window);
}

template <class A> void io(A &a, SpatVectorProxy &x) { io(a, x.v); }

template <class A> void io(A &a, SpatVectorCollection &x) { all(a, x.v, x.names); }

template <class A> void io(A &a, SpatNetwork &x) {
	all(a, x.node_x, x.node_y, x.edge_from, x.edge_to, x.edge_x, x.edge_y, x.edge_source,
		x.edge_length, x.edge_weight, x.weighted, x.directed, x.srs, x.extent, x.edge_df);
}

template <class A> void io(A &a, SpatRasterSource &x) {
	if (A::reading) x.gdalconnection = NULL;
	// geometry
	all(a, x.ncol, x.nrow, x.nlyr, x.nlyrfile, x.extent, x.extset, x.rotated, x.flipped,
		x.m_x_wrap, x.srs, x.layers);
	io(a, x.hasWindow);
	if (x.hasWindow) {
		all(a, x.window.full_extent, x.window.full_ncol, x.window.full_nrow, x.window.off_row,
			x.window.off_col, x.window.expanded, x.window.expand);
	}
	all(a, x.has_geolocation, x.has_gcps, x.geoloc_srs, x.geoloc_x, x.geoloc_y);
	// multidimensional
	io(a, x.is_multidim);
	if (x.is_multidim) {
		all(a, x.m_arrayname, x.m_ndims, x.m_dims, x.m_names, x.m_size, x.m_order, x.m_subset,
			x.m_hasNA);
		if (!x.m_hasNA) x.m_missing_value = NAN;
		io(a, x.m_missing_value);
	}
	// metadata
	all(a, x.bmdata, x.smdata, x.names, x.source_name, x.source_name_long, x.time, x.timestep,
		x.timezone, x.hasTime, x.depth, x.depthname, x.depthunit, x.hasDepth, x.unit, x.hasUnit,
		x.blockrows, x.blockcols, x.hasRange, x.range_min, x.range_max, x.hasCategories, x.cats,
		x.valueType, x.hasColors, x.cols, x.legend, x.lyrTags);
	// file
	all(a, x.memory, x.hasValues);
	a.filename(x.filename);
	all(a, x.driver, x.dtype, x.open_ops, x.open_drivers, x.hasNAflag, x.NAflag, x.hasFileNA,
		x.fileNAflag, x.has_scale_offset, x.scale, x.offset, x.parameters_changed);
	io(a, x.values);
}

template <class A> void io(A &a, SpatRaster &x) {
	all(a, x.source, x.user_tags, x.rgb, x.rgbtype, x.rgblyrs);
}

template <class A> void io(A &a, SpatRasterCollection &x) { all(a, x.ds, x.names, x.tags); }

template <class A> void io(A &a, SpatRasterStack &x) {
	all(a, x.ds, x.names, x.long_names, x.units, x.tags);
}


// ── bytes ───────────────────────────────────────────────────────────────────

template <class T> std::string save(T &x, const std::map<std::string, std::string> &files) {
	Writer a;
	a.files = files;
	uint32_t f = FORMAT;
	a.raw(&f, sizeof(f));
	io(a, x);
	return std::move(a.buf);
}

template <class T> T load(const char *data, size_t n) {
	Reader a(data, n);
	uint32_t f = 0;
	a.raw(&f, sizeof(f));
	if (f != FORMAT) {
		throw std::runtime_error("cannot restore the object: it was made with another version of spat");
	}
	T x;
	io(a, x);
	if (a.left != 0) {
		throw std::runtime_error("cannot restore the object: the data are not valid");
	}
	return x;
}

} // namespace serialize

#endif
