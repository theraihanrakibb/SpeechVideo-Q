# Technical supplement

The independent speaker cohort comprises RAVDESS actors 05–24. The 340-row CSV contains original, fixed-advance and known-delay scores for five precision arms, plus original and delayed human references. The paired tests use 100,000 percentile bootstrap draws with seed 20261221 and actor as the resampling unit. The archive records source clip IDs and checksums, the frozen protocol, model manifests, runtime settings, analysis and plotting scripts, and warm deployment logs. [Original dataset](https://doi.org/10.5281/zenodo.1188976)

The SyncNet pipeline used 25 fps video, 16 kHz mono audio, and S3FD face tracking with a minimum track length of 25 frames, a minimum face size of 50 pixels, and detector scaling of 0.5. The analysis keeps a single track and distance matrix per scored clip and uses the zero-offset column of the ±15-frame search. The staged implementation substitutes FFmpeg's aresample async filter for the obsolete async option in run_pipeline.py and SyncNetInstance.py. [Oxford SyncNet](https://robots.ox.ac.uk/~vgg/software/lipsync/)

| Evaluator artifact | SHA-256 |
| --- | --- |
| Upstream source archive | d23528cdc34ba30c1e42de6f94dbe7c988e6daa44283c802374137c3f18bc23c |
| syncnet_v2.model | 961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442 |
| sfd_face.pth | d54a87c2b7543b64729c9a25eafd188da15fd3f6e02f0ecec76ae1b30d86c491 |
| run_pipeline.py | cf289eb8136f577984c8abde51ff0f5aad5e4edf6f073749258bb85c43d1f067 |
| run_syncnet.py | c78fe9f75665aa9e7a2bb523e4e7e3734a857137ff70b29c88a7b4893c422ded |
| SyncNetInstance.py | 4cdbbfa7d3c93157f62794b2c0ea6f5f789ddeda75835cdff3eb399afd4973d9 |
| SyncNetModel.py | 41b85aed0006546cb2d6dc9180c5bc3dac737ab80eff643022e397a349c30c22 |

