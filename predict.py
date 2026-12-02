"""Reconstruct a 4x CT volume using the published PIN weights."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from pin.model import BaselineINR3D
from pin.tiling import query_full_volume_tiled
from pin.volume_io import normalized, read_volume, write_sr

HERE = Path(__file__).resolve().parent


def load_pin(device, weights=None):
    cfg = json.loads((HERE/"configs/inference.json").read_text())
    if weights is None:
        from huggingface_hub import hf_hub_download
        weights=hf_hub_download("FengShaner/PIN",filename="pin_vodasure_x4_v1.pt")
    with open(weights,"rb") as stream:
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(1<<20),b""): h.update(block)
    if h.hexdigest()!=cfg["sha256"]:
        raise ValueError("Checkpoint checksum differs from the published v1 model")
    return _load_sr(device, weights)


def _load_sr(device, weights):
    cfg = json.loads((HERE / "configs/inference.json").read_text())
    model=BaselineINR3D(**cfg["model"])
    model.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"),strict=True)
    return model.eval().to(device)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True)
    p.add_argument("--key",help="OME-Zarr array path, e.g. REG/0")
    p.add_argument("--output",required=True)
    weights = p.add_mutually_exclusive_group()
    weights.add_argument("--custom-weights", help="Pure SR state_dict exported by Stage B")
    weights.add_argument("--weights",help="Local official checkpoint for offline inference")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tile",type=int,default=96)
    p.add_argument("--overlap",type=int,default=8)
    p.add_argument("--chunk",type=int,default=65536)
    p.add_argument("--dtype",choices=["float32","uint16"],default="float32")
    args=p.parse_args()
    if args.chunk<1 or args.tile<=args.overlap or args.overlap<0: p.error("Require chunk > 0 and tile > overlap >= 0")
    if Path(args.output).exists(): p.error("Output already exists")
    volume,meta=read_volume(args.input,args.key)
    if len(volume.shape)!=3: p.error("Expected exactly three spatial dimensions")
    shape=tuple(4*n for n in volume.shape)
    print(f"{args.device}: {volume.shape} -> {shape}; output buffers alone require at least {np.prod(shape)*(8 if args.overlap else 4)/2**30:.3f} GiB",flush=True)
    lr=torch.from_numpy(np.ascontiguousarray(normalized(volume[:])))[None,None]
    dev=torch.device(args.device)
    model = _load_sr(dev, args.custom_weights) if args.custom_weights else load_pin(dev, args.weights)
    with torch.inference_mode():
        sr=query_full_volume_tiled(model,lr,*shape,device=dev,out_device=torch.device("cpu"),tile_lr=args.tile,tile_overlap=args.overlap,tile_halo=2,tile_blend="hann",chunk_size=args.chunk)
    write_sr(args.output,sr[0,0].numpy(),meta,args.dtype)


if __name__=="__main__":
    main()

