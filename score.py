"""Score one registered SR/HR pair on the PIN benchmark grid."""
import argparse
import importlib.metadata as packages
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from skimage.metrics import structural_similarity
from aggregate import protocol_spec
from pin.volume_io import read_volume, normalized
from eval_object.config import load_profile_defaults
from eval_object.disagreement import volume_disagreement_rates
from eval_object.io import as_float01, halo_window
from eval_object.refine import _refine_unbounded_surface
from eval_object.roi import RoiBox
from eval_object.surface import CropBoundaryFlags, surface_metrics_from_halo
from eval_object.threshold import solid_mask

PROTOCOL = Path(__file__).resolve().parent / "protocol"
GRID = (1., 1., 1.)
SURFACE = ("ASSD","HD95","SurfaceDice_1p0","HRSurfaceCovered_1p0")


class Prediction:
    """Match the archived prediction's float32 normalization before masking."""
    def __init__(self, array):
        self.array = array
        self.shape = array.shape

    def __getitem__(self, key):
        return normalized(self.array[key])


def pore_counts(hr, sr, core):
    labels, count = ndimage.label(~hr, structure=ndimage.generate_binary_structure(3, 1))
    total = np.bincount(labels.ravel(), minlength=count+1)
    interior = total >= 64
    interior[0] = False
    for axis in range(3):
        interior[np.unique(np.take(labels, [0, -1], axis=axis))] = False
    surviving = np.bincount(labels[~sr], minlength=count+1)
    core_size = np.bincount(labels[core].ravel(), minlength=count+1)
    return int(core_size[interior & (surviving==0)].sum()), int(core_size[interior].sum())


def image_scores(hr, sr, device):
    from eval_object.lpips_metric import lpips_distance, LPIPSLoss
    net = LPIPSLoss("alex").eval().to(device)
    values = []
    for z in range(hr.shape[0]):
        target = normalized(hr[z])
        if np.ptp(target) < 1e-10:
            continue
        pred = sr[z]
        mse = np.mean((pred.astype(np.float64) - target.astype(np.float64))**2)
        psnr = min(100., -10*np.log10(max(mse, 1e-10)))
        ssim = structural_similarity(target.astype(np.float64), pred.astype(np.float64), data_range=1., gaussian_weights=True,
            sigma=1.5, use_sample_covariance=False, win_size=11)
        values.append((psnr, ssim, lpips_distance(pred, target, model=net, device=device)))
    means = np.mean(values, axis=0) if values else [None]*3
    return dict(zip(("psnr","ssim","lpips"), means)), len(values)


def geometry(hr, sr, box, morph, defaults, bone):
    win = halo_window(box, hr.shape, 32)
    h = solid_mask(as_float01(hr[win.slicer]), morph)
    s = solid_mask(as_float01(sr[win.slicer]), morph)
    core = win.core_in_expanded
    hc, sc = h[core], s[core]
    filled, eligible = pore_counts(h,s,core)
    result = {"roi":box.id,"filled":filled,"eligible":eligible}
    if not hc.any() or hc.all():
        return result
    options = dict(core_slices=core, spacing_um=GRID)
    surf = surface_metrics_from_halo(h,s,**options,faces=CropBoundaryFlags.from_window(win,hr.shape),
        roi_id=box.id,status="ok",fail_reason="",epsilon_registration=None,empty_hr_core=False,
        empty_sr_core=not sc.any(),tolerance_factors=(.5,1.,2.),
        volume_faces=CropBoundaryFlags.volume_from_window(win,hr.shape))
    surf = _refine_unbounded_surface(surf,roi_box=box,hr_vol=SimpleNamespace(array=hr,shape=hr.shape,spacing_um=GRID),
        sr_np=sr,morph=morph,window=win,defaults=defaults,eps_reg=None,factors=(.5,1.,2.))
    result.update({k:surf[k] for k in SURFACE})
    key = "hr_unsupported_sr_volume_rate_1p0"
    result[key] = volume_disagreement_rates(h,s,**options)[key]
    result["precision"] = float(np.count_nonzero(hc & sc)/sc.sum()) if sc.any() else None
    result["porosity_absolute_error"] = abs(float(hc.mean()-sc.mean()))
    if bone:
        result["bv_tv_absolute_error"] = result["porosity_absolute_error"]
    return result


def thickness(hr, sr, box, morph, defaults, profile):
    from eval_object.bonej import bonej_is_available
    from eval_object.morphology import expand_thickness_halo, evaluate_local_diameter_bonej
    if not bonej_is_available(defaults):
        raise RuntimeError("Configure PIN_FIJI and PIN_BONEJ to score trabecular thickness")
    halo, pre = expand_thickness_halo(box,hr.shape,GRID,hr,sr,morph,defaults,analysis_profile=profile)
    w = halo.window
    result = evaluate_local_diameter_bonej(roi=box, hr_solid_native=solid_mask(as_float01(hr[w.slicer]),morph),
        sr_solid_native=solid_mask(as_float01(sr[w.slicer]),morph), spacing_um=GRID,halo=halo,
        defaults=defaults,analysis_profile=profile,precomputed=pre)
    return result.per_roi["tb_th_absolute_error"]


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    if isinstance(value,(np.floating,float)):
        return float(value) if np.isfinite(value) else None
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("sr","hr","object","out"):
        p.add_argument("--"+arg,required=True)
    p.add_argument("--sr-key")
    p.add_argument("--hr-key",default="HR/0")
    p.add_argument("--protocol",type=Path,default=PROTOCOL/"objects.json")
    p.add_argument("--part",choices=["all","structure","image"],default="all")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu",help="LPIPS device")
    p.add_argument("--thickness",action="store_true")
    args=p.parse_args()
    spec=json.loads(args.protocol.read_text())[args.object]
    profile=spec["profile"]
    hr,_=read_volume(args.hr,args.hr_key)
    raw,_=read_volume(args.sr,args.sr_key)
    if tuple(hr.shape)!=tuple(spec["shape"]) or tuple(raw.shape)!=tuple(hr.shape):
        p.error("SR, HR and the selected protocol must share the same registered ZYX grid")
    for array in (hr,raw):
        if np.dtype(array.dtype) not in (np.dtype("uint16"),np.dtype("float32")):
            p.error(f"Expected uint16 or float32 volumes, got {array.dtype}")
    for group in ("rois","thickness_rois"):
        boxes=spec[group]
        if len({b["id"] for b in boxes})!=len(boxes):
            p.error(f"Duplicate IDs in {group}")
        for b in boxes:
            lo,hi=b["start_zyx"],b["end_zyx"]
            if len(lo)!=3 or len(hi)!=3 or not all(0<=a<z<=n for a,z,n in zip(lo,hi,hr.shape)):
                p.error(f"ROI {b['id']} lies outside the grid")
    sr=Prediction(raw)
    metrics,support,rows={},{},[]
    if args.part!="structure":
        metrics,n=image_scores(hr,sr,args.device)
        support.update({k:n for k in metrics})
    signature = protocol_spec(args.object, spec)
    if args.part!="image":
        defaults=load_profile_defaults()
        if all(key in spec for key in ("p_low", "p_high", "threshold")):
            morph=SimpleNamespace(p_low=spec["p_low"],p_high=spec["p_high"],T=spec["threshold"])
        else:
            from eval_object.threshold import derive_hr_threshold
            morph=derive_hr_threshold(hr,[RoiBox(**b) for b in spec["rois"]],
                                      percentile_low=.5,percentile_high=99.5,n_bins=4096)
            signature.update(p_low=float(morph.p_low), p_high=float(morph.p_high), threshold=float(morph.T), threshold_source="derived_from_hr")
        rows=[geometry(hr,sr,RoiBox(**b),morph,defaults,profile.startswith("bone_")) for b in spec["rois"]]
        for k in (*SURFACE,"precision","porosity_absolute_error","hr_unsupported_sr_volume_rate_1p0","bv_tv_absolute_error"):
            valid=[r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])]
            metrics[k]=float(np.mean(valid)) if valid else None
            support[k]=len(valid)
        filled=sum(r["filled"] for r in rows)
        eligible=sum(r["eligible"] for r in rows)
        metrics["pore_erasure"]=filled/eligible if eligible else None
        support["pore_erasure"]=sum(r["eligible"]>0 for r in rows)
        vals=[]
        if args.thickness and profile=="bone_trabecular":
            vals=[thickness(hr,sr,RoiBox(**b),morph,defaults,profile) for b in spec["thickness_rois"]]
            vals=[v for v in vals if np.isfinite(v)]
        metrics["tb_th_absolute_error"]=float(np.mean(vals)) if vals else None
        support["tb_th_absolute_error"]=len(vals)
    out=dict(object=args.object,profile=profile,protocol_spec=signature,metrics=metrics,support=support,rois=rows,
        sr_dtype=str(raw.dtype),hr_dtype=str(hr.dtype),lpips_device=args.device if args.part!="structure" else None,
        versions={k:packages.version(k) for k in ("numpy","scipy","scikit-image","torch","surface-distance")})
    if args.part!="structure":
        out["versions"]["lpips"]=packages.version("lpips")
    Path(args.out).write_text(json.dumps(clean(out),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
