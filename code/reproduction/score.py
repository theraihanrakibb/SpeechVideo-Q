"""Score every matched benchmark clip, plus known-delay controls."""
import argparse
import json
from pathlib import Path
import pickle
import re
import statistics
import subprocess
import sys

import os

UPSTREAM = Path(os.environ.get("SPEECHVIDEO_SYNCNET_ROOT", str(Path.home() / "SpeechVideo-Q/h20-4bit-human-pilot/sync-eval/implementation")))

def rows(folder):
    return [row for line in (folder/"measurements.jsonl").read_text().splitlines()
            if (row := json.loads(line))["timed"]]

def evaluate(name, video, output):
    log = output/(name+".log")
    with log.open("x") as stream:
        common = ["--videofile",str(video),"--reference",name,"--data_dir",str(output/"work")]
        for entry in (["run_pipeline.py","--min_track","25","--min_face_size","50","--facedet_scale","0.5"], ["run_syncnet.py"]):
            result = subprocess.run([sys.executable,*entry,*common],cwd=UPSTREAM,
                                    stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:
                return {"failure":f"{entry[0]} exit {result.returncode}"}
    folder = output/"work"/"pywork"/name
    with (folder/"tracks.pckl").open("rb") as stream:
        tracks = pickle.load(stream)
    with (folder/"activesd.pckl").open("rb") as stream:
        distances = pickle.load(stream)
    if len(tracks) != 1 or len(distances) != 1:
        return {"failure":f"expected one scored track, got {len(tracks)}"}
    def value(key):
        return float(re.search(key+r":\s+(-?[0-9.]+)",log.read_text())[1])
    return {"offset_frames_at_25fps":int(value("AV offset")), "lse_d":value("Min dist"),
            "lse_c":value("Confidence"), "zero_lag_distance":float(distances[0][:,15].mean()),
            "face_track_frames":len(tracks[0]["track"]["frame"])}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bf16",type=Path)
    parser.add_argument("q4",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    left, right = rows(args.bf16), rows(args.q4)
    key = lambda r:(r["case"],r["repeat"])
    assert left and [key(r) for r in left] == [key(r) for r in right]
    metadata = [json.loads((folder/"provenance.json").read_text()) for folder in (args.bf16,args.q4)]
    for field in ("source_revision","source_files_sha256","model_manifest_sha256","benchmark_sha256","input_manifest_sha256",
                  "inputs","gpu","torch","cuda","size","steps","inference_frames","alignment_policy"):
        assert metadata[0][field] == metadata[1][field], field
    assert (metadata[0]["mode"],metadata[1]["mode"]) == ("bf16","q4")
    output=args.output.resolve()
    output.mkdir(exist_ok=False,parents=True)
    clipped=[]
    with (output/"per-clip.jsonl").open("x") as log:
        for row in [*left,*right]:
            name=f"{row['mode']}-{row['case']}-{row['repeat']}"
            video=Path(row["output"])
            row["sync"]=evaluate(name,video,output)
            if row["repeat"] == 0:
                shifted=output/(name+"-delay.mp4")
                subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-i",str(video),"-map","0:v:0",
                                "-map","0:a:0","-c:v","copy","-af","adelay=240:all=1","-c:a","aac",
                                "-shortest",str(shifted)],check=True)
                row["delayed_sync"]=evaluate(name+"-delay",shifted,output)
            print(json.dumps(row),file=log,flush=True)
            clipped.append(row)
    def resources(mode):
        selected=[r for r in clipped if r["mode"]==mode]
        report={}
        for metric in ("end_to_end_seconds","peak_allocated_bytes","peak_reserved_bytes"):
            values=[r[metric] for r in selected]
            report[metric]={"median":statistics.median(values),"min":min(values),"max":max(values)}
        report["unscored_clips"]=sum("failure" in r["sync"] for r in selected)
        return report
    summary={mode:resources(mode) for mode in ("bf16","q4")}
    (output/"resource-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
