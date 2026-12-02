"""Calibrate the two raw anchor gradient norms on registered training pairs."""
import argparse
import hashlib
import json
import pickle
import random
import statistics
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
import zarr

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models import build_model, build_degradation
from measurement_train import render_dense_sr, forward_degradation_to_lr
from nps_dp import BandMachinery
from pair_conditioned_measurement import compute_pair_branch, make_replay_generator
from pair_conditioned_measurement_bplus import apply_affine, robust_affine_per_volume_checked
from pair_conditioned_measurement_dual_anchor import compute_loss_meas_hr, compute_loss_meas_lr, concat_grad_l2
from pin.volume_io import normalized


def digest(path):
    with Path(path).open("rb") as stream:
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def tensor(array,origin,side,device):
    key=tuple(slice(x,x+side) for x in origin)
    return torch.from_numpy(normalized(array[key]))[None,None].to(device)


def norms(model,d,lr,hr,seed,chunk):
    side=lr.shape[-1]
    mach=BandMachinery(side,lr.device)
    def degrade(m,h,l):
        return forward_degradation_to_lr(m,h,l,query_chunk_size=chunk)
    def render(x):
        return render_dense_sr(model,x,hr.shape[-2],hr.shape[-1],hr_d=hr.shape[-3],scale=4,query_chunk_size=chunk)
    def norm(loss):
        grads=torch.autograd.grad(loss,tuple(model.parameters()),allow_unused=True)
        return float(concat_grad_l2(grads).item())
    with torch.no_grad():
        a,b,fit=robust_affine_per_volume_checked(degrade(d,hr,lr),lr)
        replay,_,_=compute_pair_branch(d_model=d,forward_d=degrade,h_r=hr,l_r=lr,mach=mach,
                                       generator=make_replay_generator(seed))
    lh,_=compute_loss_meas_hr(render(replay),hr)
    gh=norm(lh)
    del lh
    if not fit["anchor_valid"]:
        return gh, None, fit["reason"]
    ll,_=compute_loss_meas_lr(apply_affine(degrade(d,render(lr),lr),a,b),lr)
    return gh,norm(ll),None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path("configs/train_core.yaml"))
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--degradation",required=True,type=Path)
    p.add_argument("--state",action="append",required=True,help="SR checkpoint or 'random'. Repeat for multiple states.")
    p.add_argument("--crops",type=int,default=2,help="Crops per training volume")
    p.add_argument("--side",type=int,default=32)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cuda")
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    cfg=yaml.safe_load(args.config.read_text())
    splits=json.loads(args.manifest.read_text())
    ids=splits["train"]
    all_ids=[n for names in splits.values() for n in names]
    if not ids or len(set(all_ids))!=len(all_ids) or any(Path(n).name!=n for n in all_ids):
        p.error("The manifest must contain disjoint splits and plain store names")
    if args.crops<1 or args.side<2:
        p.error("Expected at least one crop and a crop side of two or larger")
    d=build_degradation(cfg).to(args.device).eval().requires_grad_(False)
    d.load_state_dict(torch.load(args.degradation,weights_only=True,map_location="cpu")["degradation"])
    crops=[]
    rng=random.Random(args.seed)
    for name in ids:
        data=zarr.open_group(str(args.root/"train"/name),mode="r")
        shape=data["REG/0"].shape
        if len(shape)!=3 or tuple(4*n for n in shape)!=tuple(data["HR/0"].shape):
            raise ValueError(f"Misaligned dimensions for {name}")
        for _ in range(args.crops):
            for attempt in range(64):
                origin=tuple(rng.randrange(n-args.side+1) for n in shape)
                region=tuple(slice(x,x+args.side) for x in origin)
                signal=normalized(data["REG/0"][region])
                if np.ptp(signal)>1e-4 and np.count_nonzero(signal>0.05)>=signal.size*.01:
                    break
            else:
                raise ValueError(f"No informative LR training crop sampled in {name}")
            crops.append((name,origin,rng.randrange(2**31)))
    rows=[]
    for index,state in enumerate(args.state):
        torch.manual_seed(args.seed+index)
        model=build_model(cfg).to(args.device).eval()
        identity=f"random-seed-{args.seed+index}"
        if state!="random":
            try:
                weights=torch.load(state,map_location="cpu",weights_only=True)
            except pickle.UnpicklingError as exc:
                raise ValueError("Supply the pure SR export sr_last.pt or sr_best.pt") from exc
            model.load_state_dict(weights.get("model",weights))
            identity=digest(state)
        for name,origin,seed in crops:
            data=zarr.open_group(str(args.root/"train"/name),mode="r")
            lr=tensor(data["REG/0"],origin,args.side,args.device)
            hr=tensor(data["HR/0"],tuple(4*x for x in origin),4*args.side,args.device)
            gh,gl,reason=norms(model,d,lr,hr,seed,cfg["measurement"]["query_chunk_size"])
            rows.append(dict(volume=name,origin_zyx=origin,replay_seed=seed,state=identity,g_HR=gh if np.isfinite(gh) else None,g_LR=gl if gl is not None and np.isfinite(gl) else None,lr_fit_reason=reason))
    samples = {key: [r[key] for r in rows if r[key] is not None and r[key] > 0]
               for key in ("g_HR", "g_LR")}
    for key, values in samples.items():
        if not values:
            raise ValueError(f"No valid positive {key} gradient among {len(rows)} crop/state pairs")
    med = [statistics.median(values) for values in samples.values()]
    result=dict(c_HR=1/med[0],c_LR=1/med[1],degradation_sha256=digest(args.degradation),
                valid_support={k:len(v) for k,v in samples.items()},seed=args.seed,lr_side=args.side,precision="float32",sampling="uniform train crops; LR range > 1e-4 and at least 1% of LR voxels above 0.05",rows=rows)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
