"""BoneJ/Fiji subprocess adapter. Paths come from env or YAML, never CLI flags.

Mandatory bone metrics (Tb.Th, Tb.Sp, Conn.D) fail closed when Fiji/BoneJ is
missing. Thickness maps are **diameters** in micrometres — do not multiply by 2.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from eval_object.errors import EvaluationError

FIJI_ENV = "PIN_FIJI"
BONEJ_ENV = "PIN_BONEJ"

_FIJI_NAMES = (
    "ImageJ-linux64",
    "fiji-linux64",
    "ImageJ-linux64.exe",
    "Fiji.app/ImageJ-linux64",
    "fiji",
    "ImageJ",
)


class BoneJUnavailable(EvaluationError):
    """Fiji/BoneJ is not configured or not executable."""


@dataclass(frozen=True)
class BoneJPaths:
    fiji: Optional[Path]
    bonej: Optional[Path]
    source: str


def _yaml_bonej(defaults: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not defaults:
        return {}
    raw = defaults.get("bonej") or {}
    return raw if isinstance(raw, dict) else {}


def resolve_bonej_paths(defaults: Optional[Mapping[str, Any]] = None) -> BoneJPaths:
    if defaults is None:
        from eval_object.config import load_profile_defaults

        defaults = load_profile_defaults()
    cfg = _yaml_bonej(defaults)
    fiji_env = os.environ.get(FIJI_ENV, "").strip()
    bonej_env = os.environ.get(BONEJ_ENV, "").strip()
    fiji_raw = fiji_env or str(cfg.get("fiji") or "").strip()
    bonej_raw = bonej_env or str(cfg.get("bonej") or "").strip()
    fiji = Path(fiji_raw).expanduser() if fiji_raw else None
    bonej = Path(bonej_raw).expanduser() if bonej_raw else None
    if fiji_env:
        source = "env:PIN_FIJI"
    elif cfg.get("fiji"):
        source = "yaml:bonej.fiji"
    else:
        source = "unset"
    if fiji is not None:
        fiji = _fiji_executable(fiji)
    return BoneJPaths(fiji=fiji, bonej=bonej, source=source)


def _fiji_executable(path: Path) -> Path:
    if path.is_file() and os.access(path, os.X_OK):
        return path
    if path.is_dir():
        for name in _FIJI_NAMES:
            cand = path / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
            nested = path / "Fiji.app" / "ImageJ-linux64"
            if nested.is_file() and os.access(nested, os.X_OK):
                return nested
    which = shutil.which(str(path))
    if which:
        return Path(which)
    return path


def bonej_is_available(defaults: Optional[Mapping[str, Any]] = None) -> bool:
    paths = resolve_bonej_paths(defaults)
    if paths.fiji is None:
        return False
    return paths.fiji.is_file() and os.access(paths.fiji, os.X_OK)


def bonej_version_payload(defaults: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    paths = resolve_bonej_paths(defaults)
    return {
        "available": bonej_is_available(defaults),
        "fiji": str(paths.fiji) if paths.fiji else None,
        "bonej": str(paths.bonej) if paths.bonej else None,
        "source": paths.source,
    }


def require_bonej(defaults: Optional[Mapping[str, Any]] = None) -> BoneJPaths:
    paths = resolve_bonej_paths(defaults)
    if not bonej_is_available(defaults):
        raise BoneJUnavailable(
            "bone_trabecular requires Fiji/BoneJ for Tb.Th, Tb.Sp, and Conn.D. "
            "Set PIN_FIJI (and optionally PIN_BONEJ) or bonej.fiji in "
            "object_profile_defaults.yaml. These are not CLI flags."
        )
    return paths


def as_bonej_binary(mask: np.ndarray) -> np.ndarray:
    """Isotropic 8-bit binary, foreground=255, background=0."""
    m = np.asarray(mask, dtype=bool)
    out = np.zeros(m.shape, dtype=np.uint8)
    out[m] = 255
    return out


def _write_raw_u8(path: Path, vol: np.ndarray) -> Tuple[int, int, int]:
    arr = np.ascontiguousarray(vol, dtype=np.uint8)
    if arr.ndim != 3:
        raise EvaluationError(f"BoneJ volume must be 3D, got {arr.shape}")
    path.write_bytes(arr.tobytes())
    z, y, x = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    return z, y, x


def _resolve_saved_path(path: Path) -> Path:
    if path.is_file():
        return path
    alt = Path(str(path) + ".raw")
    if alt.is_file():
        return alt
    return path


def _read_raw_f32(path: Path, shape: Tuple[int, int, int]) -> np.ndarray:
    z, y, x = shape
    n = z * y * x
    # ImageJ "Raw Data" writes 32-bit IEEE floats big-endian.
    data = np.frombuffer(path.read_bytes(), dtype=">f4", count=n)
    if data.size != n:
        raise EvaluationError(f"BoneJ float map size {data.size} != {n} for {path}")
    return np.ascontiguousarray(data.reshape((z, y, x)))


def _read_raw_u8(path: Path, shape: Tuple[int, int, int]) -> np.ndarray:
    z, y, x = shape
    n = z * y * x
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8, count=n)
    if data.size != n:
        raise EvaluationError(f"BoneJ binary size {data.size} != {n} for {path}")
    return np.ascontiguousarray(data.reshape((z, y, x)))


def _fiji_timeout_s(defaults: Optional[Mapping[str, Any]]) -> float:
    from eval_object.config import bonej_timeout_s

    return bonej_timeout_s(defaults)


def _kill_process_group(proc: subprocess.Popen) -> None:
    """SIGTERM then SIGKILL the Fiji session, including the Java child."""
    if proc.poll() is not None:
        return
    pgid = None
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, PermissionError, OSError):
        pgid = None
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            proc.wait(timeout=15)
            return
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
    try:
        proc.kill()
    except OSError:
        pass


def _run_fiji_macro(
    fiji: Path, macro_path: Path, timeout_s: float = 1800.0
) -> subprocess.CompletedProcess:
    cmd = [str(fiji), "--headless", "--console", "-macro", str(macro_path)]
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise BoneJUnavailable(f"Fiji executable not found: {fiji}") from exc
    try:
        stdout, stderr = proc.communicate(timeout=float(timeout_s))
    except subprocess.TimeoutExpired as exc:
        _kill_process_group(proc)
        try:
            proc.communicate(timeout=15)
        except Exception:
            pass
        raise EvaluationError(f"BoneJ/Fiji timed out after {timeout_s} s") from exc
    return subprocess.CompletedProcess(cmd, int(proc.returncode or 0), stdout, stderr)


# BoneJ2 SciJava commands: IJ1 run("Thickness", ...) does not set mapChoice=Both,
# maps are IJ2 displays named *_Tb.Th / *_Tb.Sp, and results live in SharedTable.
# unit=um is unknown to ImageJ2 UnitService and NPEs in Thickness validation.
_OPEN_RAW = (
    'run("Raw...", "open=[{in_path}] image=[8-bit Unsigned] '
    'width={x} height={y} number={z} little-endian");\n'
)
_PROPS_MICRON = (
    'run("Properties...", "channels=1 slices={z} frames=1 unit=micron '
    'pixel_width={s} pixel_height={s} voxel_depth={s}");\n'
)

_THICKNESS_MACRO = (
    "setBatchMode(false);\n"
    + _OPEN_RAW
    + _PROPS_MICRON
    + 'setOption("BlackBackground", true);\n'
    'eval("script", File.openAsString("__JS_PATH__"));\n'
    'run("Quit");\n'
)

_PURIFY_MACRO = (
    "setBatchMode(false);\n"
    + _OPEN_RAW
    + 'setOption("BlackBackground", true);\n'
    'eval("script", File.openAsString("__JS_PATH__"));\n'
    'run("Quit");\n'
)

_CONN_MACRO = (
    "setBatchMode(false);\n"
    + _OPEN_RAW
    + _PROPS_MICRON
    + 'setOption("BlackBackground", true);\n'
    'eval("script", File.openAsString("__JS_PATH__"));\n'
    'run("Quit");\n'
)

_ANISO_MACRO = (
    "setBatchMode(false);\n"
    + _OPEN_RAW
    + _PROPS_MICRON
    + 'setOption("BlackBackground", true);\n'
    'run("Anisotropy", "directions={ndirs} lines={nlines} sampling={inc}");\n'
    'eval("script", File.openAsString("__JS_PATH__"));\n'
    'run("Quit");\n'
)

_JS_BOOT = """
var IJ = Java.type('ij.IJ');
var LegacyService = Java.type('net.imagej.legacy.LegacyService');
var CommandService = Java.type('org.scijava.command.CommandService');
var SharedTable = Java.type('org.bonej.utilities.SharedTable');
function pinLegacy() {
  var ls = LegacyService.getInstance();
  if (ls == null) throw 'LegacyService.getInstance() is null';
  return ls;
}
function pinCommands() {
  return pinLegacy().getContext().service(CommandService.class);
}
function pinFindImp(substr) {
  var ls = pinLegacy();
  var imap = ls.getImageMap();
  var it = imap.getImagePlusInstances().iterator();
  while (it.hasNext()) {
    var imp = it.next();
    if (('' + imp.getTitle()).indexOf(substr) >= 0) return imp;
  }
  var dit = imap.getImageDisplays().iterator();
  while (dit.hasNext()) {
    var d = dit.next();
    if (('' + d.getName()).indexOf(substr) >= 0) {
      var found = imap.lookupImagePlus(d);
      if (found == null) found = imap.registerDisplay(d);
      return found;
    }
  }
  return null;
}
function pinSaveRaw(imp, path) {
  if (imp == null) throw 'no ImagePlus to save for ' + path;
  IJ.saveAs(imp, 'Raw Data', path);
}
function pinWriteSharedTableCsv(path) {
  var t = SharedTable.getTable();
  if (t == null || t.getRowCount() < 1)
    throw 'BoneJ SharedTable is empty';
  var headers = [];
  var vals = [];
  for (var c = 0; c < t.getColumnCount(); c++) {
    headers.push('' + t.get(c).getHeader());
    var v = t.get(c).get(0);
    vals.push(v == null ? '' : '' + v);
  }
  var text = headers.join(',') + '\\n' + vals.join(',') + '\\n';
  var w = new java.io.OutputStreamWriter(new java.io.FileOutputStream(path), 'UTF-8');
  w.write(text);
  w.close();
}
"""

_THICKNESS_JS = _JS_BOOT + """
var ThicknessWrapper = Java.type('org.bonej.wrapperPlugins.ThicknessWrapper');
var inputs = new java.util.HashMap();
inputs.put('mapChoice', 'Both');
inputs.put('showMaps', java.lang.Boolean.TRUE);
inputs.put('maskArtefacts', java.lang.Boolean.TRUE);
pinCommands().run(ThicknessWrapper.class, true, inputs).get();
var th = pinFindImp('Tb.Th');
var sp = pinFindImp('Tb.Sp');
if (th == null) throw 'BoneJ Thickness map *_Tb.Th not found';
if (sp == null) throw 'BoneJ Thickness map *_Tb.Sp not found';
pinSaveRaw(th, '__TH_PATH__');
pinSaveRaw(sp, '__SP_PATH__');
"""

_PURIFY_JS = _JS_BOOT + """
var Purify = Java.type('org.bonej.plugins.Purify');
var inputs = new java.util.HashMap();
inputs.put('makeCopy', java.lang.Boolean.FALSE);
inputs.put('showPerformance', java.lang.Boolean.FALSE);
pinCommands().run(Purify.class, true, inputs).get();
var imp = pinFindImp('_purified');
if (imp == null) imp = IJ.getImage();
pinSaveRaw(imp, '__OUT_PATH__');
"""

_CONN_JS = _JS_BOOT + """
var Connectivity = Java.type('org.bonej.plugins.Connectivity');
SharedTable.reset();
pinCommands().run(Connectivity.class, true).get();
pinWriteSharedTableCsv('__CSV_PATH__');
"""

_ANISO_JS = _JS_BOOT + """
pinWriteSharedTableCsv('__CSV_PATH__');
"""


def _js_path_literal(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "\\'")


def _write_macro_with_js(tdir: Path, stem: str, macro: str, js: str) -> Path:
    js_path = tdir / f"{stem}.js"
    js_path.write_text(js, encoding="utf-8")
    js_open = _js_path_literal(js_path)
    macro_path = tdir / f"{stem}.ijm"
    macro_path.write_text(macro.replace("__JS_PATH__", js_open), encoding="utf-8")
    return macro_path


def bonej_thickness_maps(
    mask: np.ndarray,
    spacing_iso_um: float,
    defaults: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (Tb.Th, Tb.Sp) diameter maps in µm. Do not multiply by 2."""
    paths = require_bonej(defaults)
    binary = as_bonej_binary(mask)
    s = float(spacing_iso_um)
    with tempfile.TemporaryDirectory(prefix="pin_bonej_th_") as tmp:
        tdir = Path(tmp)
        inn = tdir / "mask.raw"
        th_path = tdir / "tbth.raw"
        sp_path = tdir / "tbsp.raw"
        z, y, x = _write_raw_u8(inn, binary)
        js = _THICKNESS_JS.replace("__TH_PATH__", _js_path_literal(th_path)).replace(
            "__SP_PATH__", _js_path_literal(sp_path)
        )
        macro = _THICKNESS_MACRO.format(in_path=inn, x=x, y=y, z=z, s=s)
        macro_path = _write_macro_with_js(tdir, "thickness", macro, js)
        proc = _run_fiji_macro(paths.fiji, macro_path, timeout_s=_fiji_timeout_s(defaults))
        th_saved = _resolve_saved_path(th_path)
        sp_saved = _resolve_saved_path(sp_path)
        if proc.returncode != 0 or not th_saved.is_file() or not sp_saved.is_file():
            raise EvaluationError(
                "BoneJ Thickness subprocess failed "
                f"(exit {proc.returncode}): {proc.stderr[-800:] if proc.stderr else proc.stdout[-800:]}"
            )
        th = _read_raw_f32(th_saved, (z, y, x))
        sp = _read_raw_f32(sp_saved, (z, y, x))
    # Calibrated BoneJ maps are already µm diameters. If values look like
    # pixel diameters (max close to axis length, not physical µm), scale once.
    th = _ensure_diameter_um(th, binary.astype(bool), s)
    sp = _ensure_diameter_um(sp, np.logical_not(binary.astype(bool)), s)
    return th, sp


def _ensure_diameter_um(raw: np.ndarray, phase: np.ndarray, s_iso: float) -> np.ndarray:
    """BoneJ maps are calibrated diameters in µm. Never scale by s_iso or ×2."""
    arr = np.asarray(raw, dtype=np.float64)
    m = np.asarray(phase, dtype=bool)
    vals = arr[m]
    vals = vals[np.isfinite(vals) & (vals > 0.0)]
    if vals.size == 0:
        return arr * 0.0
    # ThicknessWrapper sets calibratePixels=true; Properties unit=micron.
    _ = s_iso
    return arr


def bonej_purify(mask: np.ndarray, defaults: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """Keep largest foreground and background particles (BoneJ Purify)."""
    paths = require_bonej(defaults)
    binary = as_bonej_binary(mask)
    with tempfile.TemporaryDirectory(prefix="pin_bonej_pu_") as tmp:
        tdir = Path(tmp)
        inn = tdir / "mask.raw"
        outp = tdir / "purified.raw"
        z, y, x = _write_raw_u8(inn, binary)
        js = _PURIFY_JS.replace("__OUT_PATH__", _js_path_literal(outp))
        macro = _PURIFY_MACRO.format(in_path=inn, x=x, y=y, z=z)
        macro_path = _write_macro_with_js(tdir, "purify", macro, js)
        proc = _run_fiji_macro(paths.fiji, macro_path, timeout_s=_fiji_timeout_s(defaults))
        saved = _resolve_saved_path(outp)
        if proc.returncode != 0 or not saved.is_file():
            raise EvaluationError(
                "BoneJ Purify subprocess failed "
                f"(exit {proc.returncode}): {proc.stderr[-800:] if proc.stderr else proc.stdout[-800:]}"
            )
        raw = _read_raw_u8(saved, (z, y, x))
    return raw > 0


def _parse_connectivity_csv(text: str) -> Dict[str, float]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise EvaluationError("BoneJ Connectivity wrote an empty Results table")
    # ImageJ Results: header then one row, or "Key,Value" pairs.
    if "," in lines[0]:
        header = [h.strip().strip('"') for h in lines[0].split(",")]
        if len(lines) >= 2:
            vals = [v.strip().strip('"') for v in lines[1].split(",")]
            row = {header[i]: vals[i] if i < len(vals) else "" for i in range(len(header))}
        else:
            row = {}
    else:
        row = {}
        for ln in lines:
            if "\t" in ln:
                k, _, v = ln.partition("\t")
            elif ":" in ln:
                k, _, v = ln.partition(":")
            else:
                continue
            row[k.strip()] = v.strip()
    chi = _first_float(
        row,
        (
            "Euler ch.",
            "Euler char. (χ)",
            "Euler characteristic",
            "Euler",
            "chi",
            "χ",
        ),
    )
    delta = _first_float(
        row,
        (
            "Δ(χ)",
            "Corrected Euler (Δχ)",
            "Corrected Euler",
            "delta_chi",
            "Δχ",
            "Delta Chi",
        ),
    )
    if chi is None:
        raise EvaluationError(f"BoneJ Connectivity missing χ in {row!r}")
    if delta is None:
        raise EvaluationError(
            f"connectivity_parse_failed: BoneJ Connectivity missing Δχ in {row!r}"
        )
    return {"chi": float(chi), "delta_chi": float(delta)}


def _first_float(row: Mapping[str, Any], names: Sequence[str]) -> Optional[float]:
    lower = {str(k).strip().lower(): v for k, v in row.items()}

    def _to_float(v: Any) -> Optional[float]:
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    for name in names:
        parsed = _to_float(lower.get(name.lower()))
        if parsed is not None:
            return parsed
    for name in names:
        key = name.lower()
        for k, v in lower.items():
            if key not in k:
                continue
            # BoneJ2: do not take "chi" from "Connectivity" or "χ" from "Δ(χ)".
            if key == "chi" and "connectivity" in k:
                continue
            if key == "χ" and "Δ" in k:
                continue
            parsed = _to_float(v)
            if parsed is not None:
                return parsed
    return None


def bonej_connectivity(
    mask: np.ndarray,
    spacing_iso_um: float,
    defaults: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    """Return BoneJ χ and Δχ (corrected Euler). β1 and Conn.D are computed in topology."""
    paths = require_bonej(defaults)
    binary = as_bonej_binary(mask)
    s = float(spacing_iso_um)
    with tempfile.TemporaryDirectory(prefix="pin_bonej_conn_") as tmp:
        tdir = Path(tmp)
        inn = tdir / "mask.raw"
        csv_path = tdir / "conn.csv"
        z, y, x = _write_raw_u8(inn, binary)
        js = _CONN_JS.replace("__CSV_PATH__", _js_path_literal(csv_path))
        macro = _CONN_MACRO.format(in_path=inn, x=x, y=y, z=z, s=s)
        macro_path = _write_macro_with_js(tdir, "conn", macro, js)
        proc = _run_fiji_macro(paths.fiji, macro_path, timeout_s=_fiji_timeout_s(defaults))
        saved = _resolve_saved_path(csv_path)
        if proc.returncode != 0 or not saved.is_file():
            raise EvaluationError(
                "BoneJ Connectivity subprocess failed "
                f"(exit {proc.returncode}): {proc.stderr[-800:] if proc.stderr else proc.stdout[-800:]}"
            )
        parsed = _parse_connectivity_csv(saved.read_text(encoding="utf-8", errors="replace"))
    return parsed


def bonej_mil_anisotropy(
    mask: np.ndarray,
    spacing_iso_um: float,
    defaults: Optional[Mapping[str, Any]] = None,
    *,
    n_dirs: int = 2000,
    n_lines: int = 10000,
    sampling_increment: float = 1.73,
) -> Dict[str, float]:
    """BoneJ MIL DA hook. Do not call unless ``da.protocol_version`` is validated."""
    paths = require_bonej(defaults)
    binary = as_bonej_binary(mask)
    s = float(spacing_iso_um)
    with tempfile.TemporaryDirectory(prefix="pin_bonej_da_") as tmp:
        tdir = Path(tmp)
        inn = tdir / "mask.raw"
        csv_path = tdir / "da.csv"
        z, y, x = _write_raw_u8(inn, binary)
        js = _ANISO_JS.replace("__CSV_PATH__", _js_path_literal(csv_path))
        macro = _ANISO_MACRO.format(
            in_path=inn,
            x=x,
            y=y,
            z=z,
            s=s,
            ndirs=int(n_dirs),
            nlines=int(n_lines),
            inc=float(sampling_increment),
        )
        macro_path = _write_macro_with_js(tdir, "da", macro, js)
        proc = _run_fiji_macro(paths.fiji, macro_path, timeout_s=_fiji_timeout_s(defaults))
        saved = _resolve_saved_path(csv_path)
        if proc.returncode != 0 or not saved.is_file():
            raise EvaluationError(
                "BoneJ Anisotropy subprocess failed "
                f"(exit {proc.returncode}): {proc.stderr[-800:] if proc.stderr else proc.stdout[-800:]}"
            )
        text = saved.read_text(encoding="utf-8", errors="replace")
    da = _parse_da_csv(text)
    return da


def _parse_da_csv(text: str) -> Dict[str, float]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    row: Dict[str, str] = {}
    if lines and "," in lines[0] and len(lines) >= 2:
        header = [h.strip().strip('"') for h in lines[0].split(",")]
        vals = [v.strip().strip('"') for v in lines[1].split(",")]
        row = {header[i]: vals[i] if i < len(vals) else "" for i in range(len(header))}
    da = _first_float(row, ("Degree of Anisotropy", "DA", "da"))
    if da is None:
        raise EvaluationError(f"BoneJ Anisotropy missing DA in {row!r}")
    return {"da": float(da)}
