import json
import os
import runpy
import time

import torch
import wan

mode = os.environ["PILOT_MODE"]
init = wan.WanS2V.__init__
generate = wan.WanS2V.generate

@torch.no_grad()
def configure(model):
    eligible = {
        name: layer for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear) and layer.in_features % 64 == 0
    }
    audio, control = set(), set()
    for block, injector in model.audio_injector.injected_block_id.items():
        for projection in ("q", "k", "v", "o"):
            audio_name = f"audio_injector.injector.{injector}.{projection}"
            control_name = f"blocks.{block}.cross_attn.{projection}"
            assert eligible[audio_name].weight.shape == eligible[control_name].weight.shape
            audio.add(audio_name)
            control.add(control_name)
    assert audio and audio.isdisjoint(control)
    def count(names):
        return sum(eligible[name].weight.numel() for name in names)
    assert count(audio) == count(control)
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=next(model.parameters()).device)
    mids = (levels[:-1] + levels[1:]) / 2

    def round_chunk(chunk):
        x = chunk.float().reshape(-1, 64)
        scale = (x.abs().amax(1, keepdim=True) / 6).to(torch.bfloat16).float()
        scale = torch.where(scale > 0, scale, 1)
        z = (x.abs() / scale).contiguous()
        code = torch.bucketize(z, mids)
        code += ((code < 7) & (z == mids[code.clamp_max(6)]) & (code % 2 == 1))
        return (levels[code] * scale * x.sign()).reshape_as(chunk).to(chunk.dtype)

    keep = {"bf16": eligible.keys(), "uniform4": set(), "audio_bf16": audio, "control_bf16": control,
            "ranked_bf16": set()}[mode]
    ranking = {}
    if mode == "ranked_bf16":
        from collections import Counter
        quotas = Counter(tuple(eligible[name].weight.shape) for name in audio)
        for shape, quota in quotas.items():
            scores = []
            for name, layer in eligible.items():
                if tuple(layer.weight.shape) != shape:
                    continue
                error = torch.zeros((),device=levels.device)
                norm = torch.zeros_like(error)
                for chunk in layer.weight.split(128,dim=0):
                    x = chunk.float()
                    error += (x - round_chunk(chunk).float()).square().sum()
                    norm += x.square().sum()
                score = (error / norm.clamp_min(1e-30)).item()
                scores.append((score,name))
            scores.sort(key=lambda item:(-item[0],item[1]))
            assert len(scores) >= quota
            keep.update(name for score,name in scores[:quota])
            ranking[str(shape)] = scores
        assert count(keep) == count(audio)
    n16 = count(keep)
    n4 = count(eligible) - n16
    print(json.dumps({"mode": mode, "eligibles": len(eligible), "bf16_weights": n16, "4bit_weights": n4,
                      "modeled_weight_bytes": 2*n16 + n4//2 + 2*(n4//64),
                      "audio_projection_weights": count(audio), "control_projection_weights": count(control),
                      "protected_audio_weights": count(audio.intersection(keep)),
                      "bf16_linears": sorted(keep), "generic_scores": ranking,
                      "execution": "E2M1 group 64 QDQ; torch BF16"}), flush=True)
    if not n4:
        return
    for name, layer in eligible.items():
        if name not in keep:
            for chunk in layer.weight.split(128, dim=0):
                chunk.copy_(round_chunk(chunk))

def initialize(self, *args, **kwargs):
    init(self, *args, **kwargs)
    configure(self.noise_model)

def timed_generate(self, *args, **kwargs):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = generate(self, *args, **kwargs)
    torch.cuda.synchronize()
    print(f"generation_wall_seconds={time.perf_counter() - start:.3f}", flush=True)
    return result

wan.WanS2V.__init__ = initialize
wan.WanS2V.generate = timed_generate
torch.cuda.reset_peak_memory_stats()
runpy.run_path("generate.py", run_name="__main__")
torch.cuda.synchronize()
print(f"peak_allocated_bytes={torch.cuda.max_memory_allocated()}")
