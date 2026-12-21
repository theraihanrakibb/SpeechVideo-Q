import json
from pathlib import Path
import sys
import numpy as np

root=Path(sys.argv[1])
modes=("bf16","uniform4","audio_bf16","control_bf16","ranked_bf16")
mixed=modes[2:]
actors=[f"{idx:02}" for idx in range(5,25)]
pairs=[]
failures=[]
inventories={}
for actor in actors:
    path=root/"evaluation"/actor/"metrics.json"
    if not path.is_file():
        failures.append({"actor":actor,"reason":"Missing evaluation"})
        continue
    row=json.loads(path.read_text())
    eligible=True
    for arm in modes:
        record=row["arms"].get(arm,{})
        corrected=record.get("aligned",{})
        if "zero_lag_distance" not in corrected.get("normal",{}):
            failures.append({"actor":actor,"arm":arm,"reason":record.get("failure",corrected.get("normal",{}))})
            eligible=False
        elif not corrected["delay_valid"] or "failure" in record["original"]:
            failures.append({"actor":actor,"arm":arm,"reason":"Control or original score invalid"})
    if not row["reference"]["delay_valid"]:
        failures.append({"actor":actor,"reason":"Human-reference delay control failed"})
    per_arm={}
    for arm in mixed:
        log_path=root/"generation"/f"{arm}-{actor}.log"
        if log_path.is_file():
            log=log_path.read_text(errors="replace")
            record=next((json.loads(line) for line in log.splitlines() if line.startswith('{"mode":') and '"modeled_weight_bytes"' in line),None)
            if record:
                per_arm[arm]=(record["modeled_weight_bytes"],record["bf16_linears"])
    if set(per_arm)!=set(mixed) or len({per_arm[m][0] for m in mixed})!=1:
        failures.append({"actor":actor,"reason":"Missing inventory or unmatched modeled bytes"})
    elif inventories and per_arm!=inventories:
        failures.append({"actor":actor,"reason":"Allocation inventory differs across actors"})
    elif not inventories:
        inventories=per_arm
    if eligible:
        pairs.append(row)
summary={"target_actors":len(actors),"paired_actors":[r["actor"] for r in pairs],"failures":failures,
         "modeled_bytes":{m:inventories[m][0] for m in inventories},"pass":False}
if pairs:
    endpoint="zero_lag_distance"
    endpoints=(endpoint,"lse_d","lse_c","face_track_frames","offset_frames_at_25fps")
    aligned={m:[r["arms"][m]["aligned"]["normal"] for r in pairs] for m in modes}
    summary["aligned_means"]={m:{k:float(np.mean([abs(x[k]) if k=="offset_frames_at_25fps" else x[k] for x in aligned[m]])) for k in endpoints} for m in modes}
    originals={m:[r["arms"][m]["original"] for r in pairs if endpoint in r["arms"][m].get("original",{})] for m in modes}
    summary["original_means"]={m:{k:float(np.mean([abs(x[k]) if k=="offset_frames_at_25fps" else x[k] for x in originals[m]])) for k in endpoints} for m in modes if originals[m]}
    rng=np.random.default_rng(20261221)
    draws=rng.integers(0,len(pairs),size=(100000,len(pairs)))
    contrasts={}
    audio=aligned["audio_bf16"]
    for control in ("control_bf16","ranked_bf16","uniform4"):
        differences=np.array([b[endpoint]-a[endpoint] for a,b in zip(audio,aligned[control],strict=True)])
        abs_offset=np.mean([abs(a["offset_frames_at_25fps"])-abs(b["offset_frames_at_25fps"]) for a,b in zip(audio,aligned[control],strict=True)])
        contrasts[control]={"mean_improvement":float(differences.mean()),"confidence_97_5":np.quantile(differences[draws].mean(axis=1),[.0125,.9875]).tolist(),"audio_minus_control_mean_absolute_offset":float(abs_offset),"actor_improvements":dict(zip(summary["paired_actors"],differences.tolist(),strict=True))}
    summary["contrasts"]=contrasts
    summary["pass"]=len(pairs)==len(actors) and not failures and contrasts["uniform4"]["mean_improvement"]>0 and all(c["mean_improvement"]>=.10 and c["confidence_97_5"][0]>0 and c["audio_minus_control_mean_absolute_offset"]<=0 for c in (contrasts["control_bf16"],contrasts["ranked_bf16"]))
with (root/"locked-analysis.json").open("x") as stream:
    json.dump(summary,stream,indent=2)
print(json.dumps(summary,indent=2))

