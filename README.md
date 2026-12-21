# SpeechVideo-Q

**Quantization Sensitivity of Audio Conditioning in Speech-Driven Video Diffusion**

SpeechVideo-Q evaluates whether keeping audio-injection weights in BF16 improves lip sync under an equal modeled 4-bit storage budget on Wan2.2-S2V-14B. It also measures how a fixed audio-alignment policy changes comparisons among precision allocations.

## Results

| Measurement | Finding |
| --- | --- |
| Independent precision comparison | 20 RAVDESS speakers, five precision arms and 100 generated clips |
| Audio preservation vs. matched controls | Mean aligned gain of 0.061 SyncNet units against each control, below the predeclared 0.10 practical threshold |
| Sensitivity to alignment | Exploratory paired contrast changed by 0.085 SyncNet units versus generic ranking, with a 97.5% interval of 0.018 to 0.154 |
| Packed NF4 on H20 | 43.9% lower median peak allocated VRAM and 2.2% higher median end-to-end latency in a separate two-input pilot |

- [Derived data and result summaries](results/study/)
- [Reproduction guide and hardware configuration](docs/study/README.md)
- [Study code and CPU table verifier](code/reproduction/)

To reproduce the reported actor-level scores and intervals with Python 3 and NumPy:

```console
python code/reproduction/reproduce_tables.py
```

The matched-budget comparison uses E2M1 quantize–dequantize with BF16 execution. The H20 resource measurement uses persistent packed NF4 with BF16 compute. The study is scoped to the tested checkpoint and speech clips.

SpeechVideo-Q follows an earlier project titled *NVFP4-DiT: Efficient 4-Bit Audio-Guided Video Diffusion Transformers for Low-Cost Video Generation*. The legacy prototype and its archived figures are historical project material. The measurements above come from the Wan2.2-S2V study.

Source recordings are available from [RAVDESS](https://doi.org/10.5281/zenodo.1188976) under its license. This repository does not redistribute participant media or model weights. The [code license](LICENSE) applies to original project code.

