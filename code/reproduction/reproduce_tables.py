from pathlib import Path
import csv
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"results"/"study"
with (DATA/"actor_metrics.csv").open(newline="",encoding="utf-8") as stream:
    rows=list(csv.DictReader(stream))
assert len(rows)==340
keys={(r["actor_id"],r["arm"],r["scoring_condition"]) for r in rows}
assert len(keys)==len(rows)
locked=json.loads((DATA/"confirmatory_summary.json").read_text())
actors=sorted({r["actor_id"] for r in rows})
assert actors==locked["paired_actors"]==[f"{i:02d}" for i in range(5,25)]
modes=("bf16","uniform4","audio_bf16","control_bf16","ranked_bf16")
native="original"
aligned="advance_187_5_ms"
by={(r["actor_id"],r["arm"],r["scoring_condition"]):r for r in rows}
for actor in actors:
    real=by[actor,"human_reference","delayed_240_ms"]
    assert abs(int(real["delay_control_change_frames"])+6)<=1
    for mode in modes:
        clip=by[actor,mode,"advance_then_delay_240_ms"]
        assert abs(int(clip["delay_control_change_frames"])+6)<=1
for condition,key in ((native,"original_means"),(aligned,"aligned_means")):
    for mode in modes:
        for metric in ("zero_lag_distance","lse_d","lse_c","face_track_frames","offset_frames_at_25fps"):
            values=[float(by[a,mode,condition][metric]) for a in actors]
            if metric=="offset_frames_at_25fps":
                values=np.abs(values)
            np.testing.assert_allclose(np.mean(values),locked[key][mode][metric],rtol=0,atol=1e-10)
rng=np.random.default_rng(20261221)
draws=rng.integers(0,len(actors),size=(100000,len(actors)))
def differences(mode, condition):
    return np.array([float(by[a,mode,condition]["zero_lag_distance"])-float(by[a,"audio_bf16",condition]["zero_lag_distance"]) for a in actors])
for mode,control in locked["contrasts"].items():
    paired=differences(mode,aligned)
    ci=np.quantile(paired[draws].mean(axis=1),[.0125,.9875])
    np.testing.assert_allclose(ci,control["confidence_97_5"],rtol=0,atol=1e-10)
    np.testing.assert_allclose(np.mean(paired),control["mean_improvement"],rtol=0,atol=1e-10)
    print(f"{mode}: {paired.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]")
explore=json.loads((DATA/"exploratory_alignment_contrasts.json").read_text())
for mode,control in explore.items():
    for label,vec in (("original",differences(mode,native)),("change_with_alignment",differences(mode,aligned)-differences(mode,native))):
        np.testing.assert_allclose(float(vec.mean()),control[label]["mean"],rtol=0,atol=1e-10)
        np.testing.assert_allclose(np.quantile(vec[draws].mean(axis=1),[.0125,.9875]),control[label]["confidence_97_5"],rtol=0,atol=1e-10)
print("Verified 20 paired speakers, 340 metric rows, known-delay controls, and all paired intervals.")

