"""Link official VoDaSuRe stores into PIN's train/val/test layout on Linux."""
import argparse
import json
from pathlib import Path
from itertools import chain


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True,help="Parent of the official train/ and test/ directories")
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=Path(__file__).resolve().parent/"protocol/splits.json")
    args=p.parse_args()
    splits=json.loads(args.manifest.read_text())
    names=list(chain.from_iterable(splits.values()))
    if set(splits)!={"train","val","test"} or len(names)!=len(set(names)):
        p.error("Expected three disjoint splits")
    jobs=[]
    for split,ids in splits.items():
        for name in ids:
            if Path(name).name!=name or not name.endswith(".zarr"):
                p.error(f"Invalid store name {name}")
            src=args.source/("train" if split=="val" else split)/name
            if not src.is_dir() and split=="val":
                src=args.source/"val"/name
            if not src.is_dir():
                p.error(f"Missing {src}")
            dest=args.root/split/name
            if (dest.exists() or dest.is_symlink()) and dest.resolve()!=src.resolve():
                p.error(f"Existing destination differs: {dest}")
            jobs.append((src.resolve(),dest))
    for src,dest in jobs:
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            dest.symlink_to(src,target_is_directory=True)
    print({s:len(ids) for s,ids in splits.items()})


if __name__=="__main__":
    main()
