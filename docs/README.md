# SpeechVideo-Q

*Quantization Sensitivity of Audio Conditioning in Speech-Driven Video Diffusion*

The earlier title, *NVFP4-DiT: Efficient 4-Bit Audio-Guided Video Diffusion Transformers for Low-Cost Video Generation*, is retired. This work continues as **SpeechVideo-Q**.

Does 4-bit weight quantization weaken a video diffusion model’s response to speech? We’re testing whether keeping audio-conditioning layers at higher precision preserves lip sync under the same weight-memory budget.

## Repository

| Folder | Contents |
| --- | --- |
| [`code/`](../code/) | Prototype code and instructions for running synthetic smoke tests |
| [`results/`](../results/) | Prototype outputs and smoke-test logs |
| [`docs/`](.) | Project documentation and [archived figures](legacy-figures/) |

**Status:** The speech-driven evaluation is in progress. The current outputs are from the synthetic prototype.

[MIT license](LICENSE)
