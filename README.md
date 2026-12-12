# Thermal Infrared Object Detection with YOLOv8s

An object detection pipeline for localizing dogs and people in color-mapped thermal infrared images. It combines transfer learning with modular Python commands for dataset validation, training, evaluation, and single-image inference. Portable configuration and a documented notebook support local use.

| Highlight | Result |
|---|---|
| Model and compute | COCO-pretrained YOLOv8s fine-tuned on an NVIDIA Tesla T4 |
| Dataset | 203 thermal images · 142 train · 41 validation · 20 test |
| Historical test performance | **86.87% mAP@0.5** · **70.23% mAP@0.5:0.95** |
| Software validation | **13 tests passed**, plus CUDA and installed detection-validator checks |

![Six historical YOLOv8s test predictions with boxes and confidence scores](assets/test-predictions.png)

*Saved test predictions at confidence 0.30. The original display may swap red and blue channels.*

## Problem and approach

Conventional visible-light cameras can struggle to capture enough detail for object detection in low-light and nighttime scenes. Thermal infrared cameras detect emitted radiation, revealing temperature contrast even in darkness.

This project explores deep learning-based object detection in thermal imagery by fine-tuning a COCO-pretrained YOLOv8s model to detect and localize people and dogs. The pipeline validates the dataset, produces bounding boxes and class scores, and evaluates detections with Intersection over Union (IoU).

### Potential applications

- Nighttime monitoring
- Wildlife observation
- Search and rescue
- Intelligent surveillance systems

The recorded evaluation covers 20 held-out images. Each application would require separate deployment validation.

**Stack** · Python, PyTorch, Ultralytics YOLOv8, CUDA, NumPy, Matplotlib, Jupyter, Google Colab, Conda, Git, and VS Code.

## Dataset and training

[**Thermal Dogs and People v1**](https://universe.roboflow.com/joseph-nelson/thermal-dogs-and-people/dataset/1) by **Joseph Nelson** is distributed through **Roboflow Universe** and declared Public Domain there. The images were captured with a Seek Compact XR using the Spectra palette. Roboflow auto-oriented and stretched the export to **416 × 416**, with no export-time augmentation. YOLO labels use normalized bounding boxes with `0: dog` and `1: person`. Empty labels represent background images. [Labeled training examples](assets/training-samples.png)

YOLOv8s uses a convolutional backbone, multi-scale features, and an anchor-free detection head. The original run fine-tuned COCO detection weights for the two thermal classes on Google Colab. It used a batch size of **16**, up to **50 epochs**, and patience **10**. Ultralytics selected AdamW with an initial learning rate of **0.001667** and logged momentum of **0.9**. Training-time augmentation included mosaic, horizontal flips, and HSV changes. Training stopped at **epoch 13** and retained the checkpoint from **epoch 3**. [Training and validation curves](assets/training-curves.png) · [YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8/)

## Historical test results

| Scope | Precision | Recall | AP or mAP@0.5 | AP or mAP@0.5:0.95 | Calculated F1 |
|---|---:|---:|---:|---:|---:|
| Overall | 87.70% | 83.13% | **86.87%** | **70.23%** | 85.35% |
| Dog | 75.40% | 72.73% | 80.16% | 70.95% | 74.04% |
| Person | 100.00% | 93.54% | 93.57% | 69.52% | 96.66% |

The built-in Ultralytics validator used IoU-based box matching on **20 held-out images** with **11 dog instances, 16 person instances, and two background images**. Overall F1 is the harmonic mean of mean precision and recall. The scores were preserved from the original run and have not been independently reproduced. [Metrics, evaluation details, and provenance](results/README.md)

## Repository structure

| Path | Purpose |
|---|---|
| `src/`, `configs/` | Python commands and portable dataset and training settings |
| [notebooks/](notebooks/) | Walkthrough with saved figures and optional workflow instructions |
| `assets/`, `results/` | Historical figures, metrics, and evidence provenance |
| [tests/](tests/) | Lightweight software tests |

## Run locally

From the repository root, activate `thermal-yolo` and select that interpreter in VS Code. For a fresh Conda environment, run `conda create -n thermal-yolo python=3.11 pip` before activation. Install the appropriate PyTorch and torchvision wheels before the project dependencies. The validated Windows setup used Python **3.11.18**, PyTorch **2.6.0+cu124**, torchvision **0.21.0+cu124**, and Ultralytics **8.3.235**. [PyTorch installation instructions](https://pytorch.org/get-started/locally/) · [CUDA 12.4 wheel instructions](https://docs.pytorch.org/get-started/previous-versions/#v260)

For a fresh Windows environment with a compatible NVIDIA driver, the tested wheel pair is available with `python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124`.

```powershell
conda activate thermal-yolo
python -m pip install -r requirements.txt
python -m pip check
```

For Jupyter or Colab, use a compatible Python environment and select the project root as the working directory. Keep an existing compatible PyTorch pair in Colab and install the project requirements with `%pip install -r requirements.txt`. [Project notebook](notebooks/thermal_object_detection.ipynb)

### Prepare the dataset

Obtain the Roboflow v1 YOLOv8 export with `train`, `valid`, and `test` folders containing `images` and `labels`. Validation checks label pairing, image dimensions, and box coordinates. Staging copies the files into an ignored working directory, where Ultralytics can write caches. Reuse an existing staged copy at `data/thermal-dogs-and-people/`.

```powershell
python -m src.dataset validate --source "path/to/Thermal Dogs and People"
python -m src.dataset stage --source "path/to/Thermal Dogs and People"
```

### Train, evaluate, or predict

Run each workflow only when needed. Supply a trusted local `yolov8s.pt` for transfer learning or a trained two-class checkpoint for evaluation and prediction. Evaluation and prediction default to CPU. Pass `--device 0` to use CUDA. Training defaults are in [configs/train.toml](configs/train.toml). Ultralytics may fetch an AMP reference checkpoint during GPU training and a font when plotting.

```powershell
python -m src.train --weights weights/yolov8s.pt
python -m src.evaluate --weights weights/best.pt --split test
python -m src.predict --weights weights/best.pt --source "path/to/image.jpg"
```

Each workflow saves outputs to a separate directory under `runs/`. Evaluation writes box metrics and the built-in detection confusion matrix. Prediction saves the annotated image. Use the validation split during development and reserve the test split for final assessment.

## Software validation

```powershell
python -m unittest discover -s tests -v
```

All **13 software tests passed**. Local checks also verified all 203 dataset images, a CUDA tensor operation on the RTX 3050 Laptop GPU, and the installed detection validator using hand-written boxes. The original trained checkpoint is unavailable, so real-model evaluation and inference remain unverified. [Validation details](PROJECT_STATUS.md)

## Limitations and future work

The small test set and single camera and palette limit what the scores say about generalization. Deployment performance has not been validated. Future work includes evaluating across cameras and environments, grouping splits by capture session, and analyzing errors by object size and occlusion. A recovered checkpoint would enable repeat evaluation and latency and memory benchmarks.

## Author, acknowledgements, and licensing

Author: Shankar Tikaram.

The project source is licensed under the [GNU Affero General Public License v3.0 only](LICENSE) (AGPL-3.0-only). The project uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) under its upstream AGPL-3.0 terms. Thanks to Joseph Nelson and Roboflow Universe for the dataset and to Ultralytics and PyTorch contributors for the tooling. Dataset imagery and model weights have separate terms. The original trained checkpoint is unavailable. [Licensing and attribution](docs/licensing.md) ? [Contributing](CONTRIBUTING.md)
