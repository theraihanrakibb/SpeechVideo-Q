# Reproducing the SpeechVideo-Q results

## Tables from released data

Run from the repository root with Python 3 and NumPy installed:

```console
python code/reproduction/reproduce_tables.py
```

The verifier cross-checks 340 rows, all 20 speaker IDs, delay controls, native and aligned mean scores, and the paired intervals against the published result JSON. The packed result JSON summarizes a separate H20 experiment. The results directory contains derived metrics rather than source clips.

## Generation and scoring

The upstream Wan2.2-S2V source revision and the H20 environment are in [environment.json](environment.json). Obtain the checkpoint from its original provider and check the hashes in [checkpoint_file_manifest.json](checkpoint_file_manifest.json). The [RAVDESS input manifest](ravdess_input_manifest.json) names each exact source clip and checksum. The [protocol](confirmatory_protocol.md) specifies the inputs, precision arms, and analysis.

The scripts use paths to staged local dependencies. Set SPEECHVIDEO_WAN_BASE to a directory containing source/, model/, modelscope-manifest.json, and source-revision.txt when using the packed benchmark. Add the pinned Wan source and runtime dependencies to PYTHONPATH. Set SPEECHVIDEO_SYNCNET_ROOT to the evaluator implementation directory. The [technical supplement](technical_supplement.md) records the exact SyncNet/S3FD files and FFmpeg preprocessing. The main scorer expects the generation and input layout documented by its path arguments. Its output folder must be new.

The CPU verifier is tested against the included results. The GPU scripts are research snapshots with configurable dependency paths. A fresh end-to-end GPU setup needs the pinned checkpoint, evaluator weights, FFmpeg, a compatible H20 runtime, and the recorded input preparation. These setup and licensing requirements are separate from verification of the released results.

