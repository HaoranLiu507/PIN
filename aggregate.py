"""Give each benchmark acquisition equal weight on its finite metric support."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent / "protocol"
# These digests are over canonical JSON, rather than the files' raw bytes, so
# an otherwise harmless LF/CRLF conversion cannot change the trusted snapshot.
FROZEN_OBJECTS_SHA256 = "8bbb0c71fea6e163044362c602e6a388771fa835fea624c10b80fad02cda396e"
FROZEN_REFERENCE_SHA256 = "286fe39b17e9dba926d46146d2cc1420fd2178349051bb04aa5a97276653f3ff"
COLUMNS = {"psnr":"dB","ssim":"1","lpips":"1","ASSD":"HR vox","HD95":"HR vox",
    "SurfaceDice_1p0":"fraction","HRSurfaceCovered_1p0":"fraction","precision":"fraction",
    "hr_unsupported_sr_volume_rate_1p0":"%","porosity_absolute_error":"fraction",
    "bv_tv_absolute_error":"fraction","tb_th_absolute_error":"HR vox","pore_erasure":"%"}


def protocol_spec(name, spec):
    keys = ("p_low", "p_high", "threshold")
    return {
        "object": name,
        **{key: spec[key] for key in ("profile", "shape", "rois", "thickness_rois")},
        **{key: spec.get(key) for key in keys},
        "threshold_source": "provided" if all(key in spec for key in keys) else "unused",
    }


def canonical_json_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _try_canonical_json_sha256(value):
    try:
        return canonical_json_sha256(value)
    except (TypeError, ValueError):
        return None


def _load_frozen(name, expected_digest):
    try:
        data = json.loads((BASE / name).read_text(encoding="utf-8"))
        digest = canonical_json_sha256(data)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot verify frozen PIN protocol {name}: {exc}") from exc
    if digest != expected_digest:
        raise ValueError(f"Frozen PIN protocol {name} has been modified (expected {expected_digest}, got {digest})")
    return data


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _support_count(record, metric, max_count):
    support = record.get("support")
    value = support.get(metric) if isinstance(support, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    if max_count is not None and value > max_count:
        return None
    if value == 0 and _finite_number(record["metrics"].get(metric)):
        return None
    return value


def verify_comparison(record, registry, frozen, trusted):
    name = record["object"]
    if name not in frozen or name not in registry:
        raise ValueError(f"{name}: no frozen PIN protocol")
    expected = protocol_spec(name, frozen[name])
    if protocol_spec(name, registry[name]) != expected:
        raise ValueError(f"{name}: selected protocol differs from the frozen PIN definition")
    if not trusted and record.get("protocol_spec") != expected:
        raise ValueError(f"{name}: missing or different protocol_spec; rerun score.py on the frozen grid")
    ids = [row["roi"] for row in record.get("rois", [])]
    allowed = {box["id"] for box in expected["rois"]}
    if len(ids) != len(set(ids)) or not set(ids) <= allowed:
        raise ValueError(f"{name}: duplicate or unknown ROI ID")


def summarize(records, registry, pore_support=None):
    indexed = {}
    for r in records:
        name = r["object"]
        if name in indexed or name not in registry or r["profile"] != registry[name]["profile"]:
            raise ValueError(f"Duplicate, unknown or conflicting record for {name}")
        indexed[name] = r
    result=[]
    for k, unit in COLUMNS.items():
        eligible=[i for i,s in registry.items() if (k!="tb_th_absolute_error" or s["profile"]=="bone_trabecular")
                  and (k!="bv_tv_absolute_error" or s["profile"].startswith("bone_"))]
        valid=[indexed[n] for n in eligible if n in indexed and _finite_number(indexed[n]["metrics"].get(k))]
        v=mean(r["metrics"][k] for r in valid)*(100 if unit=="%" else 1) if valid else None
        count_unit="slices" if k in ("psnr","ssim","lpips") else "ROIs"
        expected=None if count_unit=="slices" else sum(len(registry[n]["thickness_rois" if k=="tb_th_absolute_error" else "rois"]) for n in eligible)
        if k == "pore_erasure" and pore_support is not None:
            expected = sum(pore_support.values())
        counts = {}
        for name in eligible:
            if name in indexed:
                roi_key = "thickness_rois" if k == "tb_th_absolute_error" else "rois"
                limit = registry[name]["shape"][0] if count_unit == "slices" else len(registry[name][roi_key])
                if k == "pore_erasure" and pore_support is not None:
                    limit = pore_support[name]
                counts[name] = _support_count(indexed[name], k, limit)
        supports = [counts[r["object"]] for r in valid]
        support_unknown = any(count is None for count in (counts.values() if count_unit == "ROIs" else supports))
        n_supported = sum(supports) if supports and not support_unknown else None
        status=("uncomputed" if not valid else "unknown_support" if support_unknown else
                "partial" if len(valid)<len(eligible) or (expected is not None and n_supported != expected)
                else "complete")
        result.append(dict(metric=k,value=v,unit=unit,objects=len(valid),expected_objects=len(eligible),
             support=n_supported,support_unit=count_unit,expected_rois=expected,status=status))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",nargs="+",type=Path,help="One score JSON per object, or reference.json")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--protocol",type=Path,default=BASE/"objects.json")
    p.add_argument("--compare-pin", action="store_true", help="Append paired ASSD on intersecting finite ROIs")
    args=p.parse_args()
    rows = []
    reference_data = None
    if args.compare_pin:
        frozen = _load_frozen("objects.json", FROZEN_OBJECTS_SHA256)
        reference_data = _load_frozen("reference.json", FROZEN_REFERENCE_SHA256)
    registry = (frozen if args.compare_pin and args.protocol == BASE / "objects.json"
                else json.loads(args.protocol.read_text(encoding="utf-8")))
    frozen_grid = _try_canonical_json_sha256(registry) == FROZEN_OBJECTS_SHA256
    if args.compare_pin and not frozen_grid:
        raise ValueError("Selected protocol differs from the frozen PIN object registry")
    for file in args.results:
        data = json.loads(file.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else [data]
        trusted = isinstance(data, list) and _try_canonical_json_sha256(data) == FROZEN_REFERENCE_SHA256
        if trusted and not args.compare_pin:
            reference_data = data
        if args.compare_pin:
            for record in records:
                verify_comparison(record, registry, frozen, trusted)
        rows.extend(records)
    # Pore erasure is defined only in cores with eligible enclosed HR voids.
    # Obtain that denominator from the verified reference for this grid.
    if frozen_grid and reference_data is None and rows and all(
        r["object"] in registry and r.get("protocol_spec") == protocol_spec(r["object"], registry[r["object"]])
        for r in rows
    ):
        # Ordinary aggregation can also run without the companion reference.
        try:
            reference_data = _load_frozen("reference.json", FROZEN_REFERENCE_SHA256)
        except ValueError:
            pass
    pore_support = None
    if frozen_grid and reference_data is not None:
        pore_support = {r["object"]: r["pore_counts"]["contributing_rois"] for r in reference_data}
    summary = summarize(rows, registry, pore_support=pore_support)
    if args.compare_pin:
        reference={r["object"]:r for r in reference_data}
        per_method,per_pin=[],[]
        count=0
        for r in rows:
            if r["object"] not in reference:
                continue
            pin={v["roi"]:v["ASSD"] for v in reference[r["object"]]["rois"]}
            pairs=[(x["ASSD"],pin[x["roi"]]) for x in r.get("rois",[]) if x.get("roi") in pin and _finite_number(x.get("ASSD")) and _finite_number(pin.get(x.get("roi")))]
            if pairs:
                per_method.append(mean(x for x,y in pairs))
                per_pin.append(mean(y for x,y in pairs))
                count+=len(pairs)
        expected=sum(len(s["rois"]) for s in reference.values())
        for name,values in [("ASSD_common_method",per_method),("ASSD_common_PIN",per_pin)]:
            summary.append(dict(metric=name,value=mean(values) if values else None,unit="HR vox",objects=len(values),
                                expected_objects=len(reference),support=count,support_unit="ROIs",expected_rois=expected,
                                status="complete" if len(values)==len(reference) and count==expected else "partial" if values else "uncomputed"))
    with args.out.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
    for s in summary:
        print(s["metric"],s["value"],s["unit"],f'({s["objects"]}/{s["expected_objects"]} objects, {s["status"]})')


if __name__=="__main__":
    main()
