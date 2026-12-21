"""Manually run BF16 or packed NF4 on the same upstream Wan checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time

BASE = Path(os.environ.get("SPEECHVIDEO_WAN_BASE", str(Path.home() / "SpeechVideo-Q/h20-baseline.by1kc9Mg")))

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def load_cases(path):
    manifest = json.loads(path.read_text())
    assert manifest["alignment_policy"].strip()
    cases = manifest["cases"]
    assert len(cases) >= 2 and len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert re.fullmatch(r"[a-zA-Z0-9_-]+", case["id"])
        for key in ("image", "audio"):
            path = Path(case[key])
            assert path.is_absolute() and path.is_file(), path
        assert case["prompt"].strip() and isinstance(case["seed"], int)
    return manifest

def prepare_packed(model, torch, bnb):
    inventory = []
    for name, layer in list(model.named_modules()):
        if type(layer) is not torch.nn.Linear or layer.in_features % 64:
            continue
        weight = layer.weight.detach()
        assert weight.is_cuda and weight.dtype == torch.bfloat16
        packed, state = bnb.functional.quantize_4bit(
            weight, blocksize=64, compress_statistics=False, quant_type="nf4",
        )
        assert packed.dtype == torch.uint8 and packed.numel() == (weight.numel() + 1)//2
        replacement = bnb.nn.Linear4bit(layer.in_features, layer.out_features,
                                       bias=layer.bias is not None, compute_dtype=torch.bfloat16,
                                       compress_statistics=False, quant_type="nf4", device="meta")
        replacement.weight = bnb.nn.Params4bit(packed, requires_grad=False, quant_state=state,
                                               blocksize=64, compress_statistics=False,
                                               quant_type="nf4", bnb_quantized=True, module=replacement)
        replacement.quant_state = state
        replacement.bias = layer.bias
        replacement.eval()
        owner, _, child = name.rpartition(".")
        setattr(model.get_submodule(owner), child, replacement)
        metadata = sum(t.untyped_storage().nbytes() for t in state.as_dict().values()
                       if isinstance(t, torch.Tensor))
        inventory.append({"layer":name, "shape":list(weight.shape), "bf16_bytes":weight.numel()*2,
                          "packed_bytes":packed.untyped_storage().nbytes(), "metadata_bytes":metadata})
    assert inventory, "No weights were packed"
    return inventory

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("bf16", "q4"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--source", type=Path, default=BASE/"source", help="Common upstream working tree used by both arms")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    assert args.repeats >= 2
    args.manifest = args.manifest.resolve()
    args.output = args.output.resolve()
    manifest = load_cases(args.manifest)
    source, checkpoint = args.source.resolve(), BASE / "model"
    assert (source / "generate.py").is_file() and (checkpoint / "config.json").is_file()
    assert (BASE / "modelscope-manifest.json").is_file()
    assert shutil.which("ffmpeg"), "Add the staged FFmpeg bin to PATH"
    if args.preflight:
        print("Input, upstream and FFmpeg preflight passed. No GPU workload launched.")
        return

    if manifest["alignment_policy"].startswith("PRE-FLIGHT ONLY"):
        raise SystemExit("Freeze Monday’s alignment policy and select benchmark inputs first.")

    import torch
    sys.path.insert(0, str(source))
    import wan
    assert torch.cuda.device_count() == 1 and "H20" in torch.cuda.get_device_name(0)
    bnb = None
    if args.mode == "q4":
        import bitsandbytes as bnb

    args.output.mkdir(exist_ok=False, parents=True)
    source_files = [source/"generate.py", *sorted((source/"wan").rglob("*.py"))]
    source_file_hashes = {str(path.relative_to(source)):digest(path) for path in source_files}
    (args.output/"source-files.json").write_text(json.dumps(source_file_hashes,indent=2)+"\n")
    provenance = {
        "source_files_sha256":digest(args.output/"source-files.json"),
        "mode": args.mode, "source_revision": (BASE/"source-revision.txt").read_text().strip(),
        "model_manifest_sha256": digest(BASE/"modelscope-manifest.json"),
        "input_manifest_sha256": digest(args.manifest), "benchmark_sha256": digest(Path(__file__)),
        "inputs": {c["id"]: {key:digest(Path(c[key])) for key in ("audio","image")} for c in manifest["cases"]},
        "gpu":torch.cuda.get_device_name(0), "visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_driver":subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).splitlines()[0],
        "torch":torch.__version__, "cuda":torch.version.cuda, "bitsandbytes":getattr(bnb,"__version__",None),
        "alignment_policy":manifest["alignment_policy"], "size":"832*480", "steps":8, "inference_frames":48,
    }
    (args.output/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    factory = wan.WanS2V
    pipeline = None

    def load_once(**kwargs):
        nonlocal pipeline
        if pipeline is None:
            pipeline = factory(**kwargs)
            if bnb is not None:
                inventory = prepare_packed(pipeline.noise_model, torch, bnb)
                (args.output/"packed-layers.json").write_text(json.dumps(inventory,indent=2)+"\n")
            torch.cuda.empty_cache()
        return pipeline

    wan.WanS2V = load_once
    os.chdir(source)
    cases = manifest["cases"]
    requests = [(False,0,cases[0])] + [(True,r,c) for r in range(args.repeats) for c in cases]
    with (args.output/"measurements.jsonl").open("x") as log:
        for measured, repeat, case in requests:
            name = f"{case['id']}-{repeat}" if measured else "cold-warmup"
            video = args.output / (name + ".mp4")
            sys.argv = ["generate.py","--task","s2v-14B","--size","832*480","--ckpt_dir",str(checkpoint),
                        "--offload_model","False","--convert_model_dtype","--prompt",case["prompt"],
                        "--image",case["image"],"--audio",case["audio"],"--num_clip","1",
                        "--infer_frames","48","--sample_steps","8","--base_seed",str(case["seed"]),
                        "--save_file",str(video)]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            runpy.run_path(str(source/"generate.py"),run_name="__main__")
            torch.cuda.synchronize()
            row = {"mode":args.mode,"case":case["id"],"repeat":repeat,"timed":measured,
                   "end_to_end_seconds":time.perf_counter()-start,
                   "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                   "output":str(video),"command":sys.argv}
            with (args.output/(name+"-decode.log")).open("xb") as decode:
                subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(video),
                                "-map","0:v:0","-map","0:a:0","-f","null","-"],
                               check=True,stdout=decode,stderr=decode)
            row["sha256"] = digest(video)
            print(json.dumps(row),file=log,flush=True)

if __name__ == "__main__":
    main()
