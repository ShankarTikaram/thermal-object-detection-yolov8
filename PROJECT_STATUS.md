# Validation and reproducibility

## Verified software environment

| Component | Validated version |
|---|---|
| Python | 3.11.18 |
| PyTorch and torchvision | 2.6.0+cu124 and 0.21.0+cu124 |
| Ultralytics | 8.3.235 |
| Local CUDA and GPU | CUDA 12.4 on an RTX 3050 Laptop GPU with 4 GB VRAM |

| Check | Result |
|---|---|
| `python -m unittest discover -s tests -v` | 13 passed. Covers dataset checks and staging, CLI arguments, metric serialization, and mocked model calls. |
| `python -m pip check` | Passed. No broken requirements. |
| Dataset validation and staging | All 203 source images validated. All 406 staged image and label files matched their source files by hash. |
| CUDA | Device detection and a one-element tensor operation passed. |
| Installed detection validator | Parsed the generated dataset configuration and passed IoU matching, background accounting, and metric export checks with hand-written boxes. |
| Portfolio files | Relative links, image paths, notebook structure, configuration consistency, and historical figure hashes passed. |

## Historical results and current scope

The original Tesla T4 run recorded **86.87% mAP@0.5** and **70.23% mAP@0.5:0.95** on 20 test images. The original notebook and three visualization outputs have verified SHA-256 hashes. The local software checks validate the workflow and validator interface. Model accuracy comes from the original recorded evaluation.

The original trained checkpoint is unavailable. Real-model inference and evaluation, deployment benchmarking, full notebook execution, and a repeat of model training were outside the validation scope. The historical results have not been independently reproduced. [Original settings, results, and provenance](results/README.md)
