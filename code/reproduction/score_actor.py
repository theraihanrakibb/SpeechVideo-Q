import importlib.util
import json
from pathlib import Path
import subprocess
import sys

root=Path(sys.argv[1]).resolve()
actor=sys.argv[2]
output=root/"evaluation"/actor
output.mkdir(parents=True,exist_ok=False)
spec=importlib.util.spec_from_file_location("score",Path(__file__).resolve().with_name("score.py"))
scorer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)
inputs=root/"curl-stage"/"inputs"
modes=("bf16","uniform4","audio_bf16","control_bf16","ranked_bf16")
def shift(src,out):
    subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-i",str(src),"-map","0:v:0","-map","0:a:0","-c:v","copy","-af","adelay=240:all=1","-c:a","aac","-shortest",str(out)],check=True)
def score(name, path):
    try:
        return scorer.evaluate(name,path,output)
    except (FileNotFoundError,IndexError,ValueError) as error:
        return {"failure":str(error)}
def paired_score(label,path):
    delayed=output/(label+"-delay.mp4")
    shift(path,delayed)
    normal,shifted=score(label,path),score(label+"-delay",delayed)
    key="offset_frames_at_25fps"
    delta=shifted[key]-normal[key] if key in normal and key in shifted else None
    return {"normal":normal,"delayed":shifted,"delay_delta_frames":delta,
            "delay_valid":delta is not None and abs(delta+6)<=1}
result={"actor":actor,"reference":paired_score("real",inputs/(actor+"-real.mp4")),"arms":{}}
for mode in modes:
    original=root/"generation"/f"{mode}-{actor}.mp4"
    if not original.with_suffix(".ready").exists():
        result["arms"][mode]={"failure":"No decoded generation output"}
        continue
    fixed=output/(mode+"-aligned.mkv")
    subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-i",str(original),
                    "-ss","0.1875","-i",str(inputs/(actor+".wav")),"-map","0:v:0","-map","1:a:0",
                    "-c:v","copy","-c:a","pcm_s16le","-shortest",str(fixed)],check=True)
    result["arms"][mode]={"original":score(mode+"-original",original),"aligned":paired_score(mode+"-aligned",fixed)}
with (output/"metrics.json").open("x") as stream:
    json.dump(result,stream,indent=2)
print(actor,flush=True)

