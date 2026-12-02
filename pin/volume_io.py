"""Single-channel 3D TIFF and OME-Zarr I/O. Array axes are always Z,Y,X."""
from pathlib import Path
import xml.etree.ElementTree as ET
import math
import numpy as np


def read_volume(path, key=None):
    path = Path(path)
    meta = {}
    if path.is_dir():
        import zarr
        root = zarr.open(str(path), mode="r")
        if hasattr(root, "shape"):
            if key:
                raise ValueError("An array store has no array key")
            return root, meta
        if not key:
            raise ValueError("Specify --key for a group, e.g. REG/0 or 0")
        array = root[key]
        parent, _, leaf = key.rpartition("/")
        group = root[parent] if parent else root
        attrs = dict(group.attrs)
        for ms in attrs.get("ome", attrs).get("multiscales", []):
            records = [d for d in ms["datasets"] if d["path"] == leaf]
            if not records:
                continue
            axes = ms["axes"]
            names = [a if isinstance(a, str) else a["name"] for a in axes]
            if names != ["z", "y", "x"]:
                raise ValueError(f"Expected ZYX axes, got {names}")
            meta["axes"] = [dict(a) if isinstance(a, dict) else {"name": a, "type":"space"} for a in axes]
            if ms.get("coordinateTransformations"):
                raise ValueError("Convert multiscales-level transforms to dataset coordinates first")
            for tr in records[0].get("coordinateTransformations", []):
                kind = tr["type"]
                if kind not in {"scale","translation"}:
                    raise ValueError(f"Unsupported coordinate transform {kind}")
                meta[kind] = list(tr[kind])
            break
        return array, meta
    import tifffile
    with tifffile.TiffFile(path) as tf:
        series = tf.series[0]
        if series.axes not in {"ZYX","QYX","IYX"}:
            raise ValueError(f"Expected one grayscale TIFF stack, found {series.axes}")
        if tf.ome_metadata:
            px = ET.fromstring(tf.ome_metadata).find(".//{*}Pixels")
            if px is not None:
                axes = [{"name": a.lower(), "type": "space"} for a in "ZYX"]
                scales = [None, None, None]
                for i, axis in enumerate("ZYX"):
                    size_key = "PhysicalSize" + axis
                    if size_key not in px.attrib:
                        continue
                    try:
                        size = float(px.attrib[size_key])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"OME-TIFF {size_key} must be a finite positive number") from exc
                    if not math.isfinite(size) or size <= 0:
                        raise ValueError(f"OME-TIFF {size_key} must be a finite positive number")
                    unit = px.attrib.get(size_key + "Unit", "µm")
                    axes[i]["unit"] = unit
                    scales[i] = size
                if any(size is not None for size in scales):
                    meta["scale"] = scales
                    meta["axes"] = axes

                translations = _plane_origin(px, scales, axes)
                if any(value is not None for value in translations):
                    meta["translation"] = translations
        return series.asarray(), meta


def _plane_origin(pixels, scales, axes):
    """Express indexed stage positions on the first voxel center of a regular grid."""
    planes = pixels.findall("{*}Plane")
    indexed = []
    for plane in planes:
        index = plane.get("TheZ")
        z = int(index) if index is not None else None
        if z is not None and not 0 <= z < int(pixels.attrib["SizeZ"]):
            raise ValueError(f"OME-TIFF TheZ={z} lies outside the volume")
        indexed.append((z, plane))

    # Prefer the explicit first slice. With unindexed planes, only the first
    # plane's position can serve as the origin without assuming a slice order.
    first = next((p for z, p in indexed if z == 0), None)
    if first is None:
        first = next((p for z, p in indexed if z is None), None)
    origin = [None, None, None]
    for z, plane in sorted(indexed, key=lambda item: item[1] is not first):
        for i, axis in enumerate("ZYX"):
            key = "Position" + axis
            if key not in plane.attrib:
                continue
            if scales[i] is None:
                raise ValueError(f"OME-TIFF {key} is present but PhysicalSize{axis} is missing")
            # OME-XML defaults stage positions to reference frame, spacing to µm.
            unit = plane.get(key + "Unit", "reference frame")
            if unit != axes[i]["unit"]:
                raise ValueError(f"OME-TIFF {key}Unit ({unit}) does not match PhysicalSize{axis}Unit ({axes[i]['unit']})")
            value = float(plane.attrib[key])
            if not math.isfinite(value):
                raise ValueError(f"OME-TIFF {key} must be finite")
            if z is None and plane is not first:
                if origin[i] is None:
                    raise ValueError(f"OME-TIFF needs TheZ to locate {key} on a later plane")
                continue
            offset = (z or 0) * scales[i] if axis == "Z" else 0.0
            candidate = value - offset
            if origin[i] is None:
                origin[i] = candidate
            elif not math.isclose(candidate, origin[i], rel_tol=1e-7, abs_tol=1e-6 * scales[i]):
                raise ValueError(f"OME-TIFF {key} values do not describe a regular axis-aligned grid")
    return origin


def normalized(a):
    a = np.asarray(a)
    if a.dtype.kind=="u" and a.dtype.itemsize==2:
        return a.astype(np.float32)/65535.0
    if a.dtype.kind=="f" and np.isfinite(a).all() and a.min()>=0 and a.max()<=1:
        return a.astype(np.float32,copy=False)
    raise ValueError("Expected uint16 or finite float in [0,1]; map scanner intensities explicitly")


def write_sr(path, sr, meta, dtype):
    path=Path(path)
    if path.exists():
        raise FileExistsError(path)
    out=sr if dtype=="float32" else np.rint(np.clip(sr,0,1)*65535).astype(np.uint16)
    axes = meta.get("axes", [{"name": a, "type": "space"} for a in "zyx"])
    raw_scale = meta.get("scale", [None] * 3)
    raw_translation = meta.get("translation", [None] * 3)
    if len(raw_scale) != 3 or len(raw_translation) != 3:
        raise ValueError("Expected three Z,Y,X entries for spacing and origin")
    known_scale = [value is not None for value in raw_scale]
    # An uncalibrated grid has unit voxel spacing; TIFF only emits calibrated axes.
    scale = np.asarray([1.0 if value is None else value for value in raw_scale], dtype=float)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("OME spacing must be finite and positive")
    step = scale / 4
    translation = np.asarray([0.0 if value is None else value for value in raw_translation], dtype=float)
    if not np.all(np.isfinite(translation)):
        raise ValueError("OME origin must be finite")
    origin = translation - 3 * scale / 8
    if path.suffix.lower()==".zarr":
        if any(known_scale) and not all(known_scale):
            raise ValueError(
                "OME-Zarr output requires complete three-axis spacing or no spacing; "
                "complete the spacing or write OME-TIFF"
            )
        import zarr
        group=zarr.open_group(str(path), mode="w-",zarr_format=3)
        group.create_array("0",data=out,chunks=tuple(min(n,64) for n in out.shape),dimension_names=("z","y","x"))
        conversions={"µm":"micrometer","μm":"micrometer","mm":"millimeter","nm":"nanometer"}
        axes=[dict(a) for a in axes]
        for a in axes:
            if "unit" in a: a["unit"]=conversions.get(a["unit"],a["unit"])
        group.attrs["ome"]={"version":"0.5","multiscales":[{"name":"PIN SR","axes":axes,"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":step.tolist()},{"type":"translation","translation":origin.tolist()}]}]}]}
    else:
        import tifffile
        if path.suffix.lower() not in {".tif",".tiff"}:
            raise ValueError("Output must end in .tif, .tiff or .zarr")
        info={"axes":"ZYX"}
        units={"micrometer":"µm","millimeter":"mm","nanometer":"nm","meter":"m"}
        plane={}
        for i,(a,ax) in enumerate(zip("ZYX",axes)):
            if known_scale[i] and "unit" in ax:
                unit = units.get(ax["unit"], ax["unit"])
                info["PhysicalSize"+a]=float(step[i])
                info["PhysicalSize"+a+"Unit"]=unit
                plane["Position"+a]=[float(origin[i]+(z*step[i] if i==0 else 0)) for z in range(out.shape[0])]
                plane["Position"+a+"Unit"]=[unit]*out.shape[0]
        if plane: info["Plane"]=plane
        tifffile.imwrite(path,out,ome=True,photometric="minisblack",metadata=info,bigtiff=out.nbytes>=2**32-2**25)

