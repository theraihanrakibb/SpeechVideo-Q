import concurrent.futures
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

root=Path(sys.argv[1])
gen=root/"generation"
modes=("bf16","uniform4","audio_bf16","control_bf16","ranked_bf16")
def check(actor):
    baseline=gen/f"bf16-{actor}.mp4"
    rows=[]
    for mode in modes:
        path=gen/f"{mode}-{actor}.mp4"
        if not path.with_suffix(".ready").exists():
            rows.append({"actor":actor,"mode":mode,"failure":"Missing decoded generation"})
            continue
        frames=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-threads","1","-i",str(path),"-map","0:v:0","-f","framemd5","-"],text=True)
        width,height=map(int,re.search(r"(?m)^#dimensions 0: ([0-9]+)x([0-9]+)",frames).groups())
        time_base=re.search(r"(?m)^#tb 0: (\S+)",frames)[1]
        row={"actor":actor,"mode":mode,"width":width,"height":height,
             "nb_frames":sum(bool(line) and not line.startswith("#") for line in frames.splitlines()),
             "time_base":time_base}
        if mode!="bf16" and baseline.with_suffix(".ready").exists():
            proc=subprocess.run(["ffmpeg","-nostdin","-hide_banner","-threads","1","-i",str(path),
                                 "-threads","1","-i",str(baseline),"-filter_complex_threads","1",
                                 "-lavfi","[0:v][1:v]ssim","-an","-f","null","-"],
                                 check=True,capture_output=True,text=True)
            row["paired_ssim_vs_bf16"]=float(re.findall(r"All:([0-9.]+)",proc.stderr)[-1])
        rows.append(row)
    return rows
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    rows=[item for group in pool.map(check,[f"{n:02}" for n in range(5,25)]) for item in group]
summary={mode:{"scored":sum(r["mode"]==mode and "failure" not in r for r in rows),
               "frame_counts":sorted({int(r["nb_frames"]) for r in rows if r["mode"]==mode and "nb_frames" in r}),
               "dimensions":sorted({(r["width"],r["height"]) for r in rows if r["mode"]==mode and "width" in r}),
               "median_ssim":statistics.median([r["paired_ssim_vs_bf16"] for r in rows if r["mode"]==mode and "paired_ssim_vs_bf16" in r]) if any(r["mode"]==mode and "paired_ssim_vs_bf16" in r for r in rows) else None}
         for mode in modes}
with (root/"visual-consistency.json").open("x") as file:
    json.dump({"summary":summary,"per_actor":rows},file,indent=2)
print(json.dumps(summary))

