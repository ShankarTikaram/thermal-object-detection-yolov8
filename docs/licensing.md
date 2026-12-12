# Licensing and attribution

The project source is licensed under the [GNU Affero General Public License v3.0 only](../LICENSE) (`AGPL-3.0-only`). See [Contributing](../CONTRIBUTING.md) for how changes are proposed to the official repository.

| Material | Source and applicable terms |
|---|---|
| Project source | Copyright Shankar Tikaram. Project Python files carry SPDX notices. The source distribution is prepared under AGPL-3.0-only. |
| Ultralytics software | Training, evaluation, and inference call the Ultralytics YOLO Python API. The project pins version 8.3.235 and links to the source under its upstream AGPL-3.0 terms. [Pinned source](https://github.com/ultralytics/ultralytics/tree/v8.3.235) · [Upstream licence](https://github.com/ultralytics/ultralytics/blob/v8.3.235/LICENSE) · [Ultralytics licensing guidance](https://www.ultralytics.com/license) |
| Pretrained weights | The training workflow expects an Ultralytics YOLOv8s detection checkpoint pretrained on COCO. No pretrained checkpoint is included. Check the upstream model terms before redistributing one. |
| Trained weights | The original fine-tuned checkpoint is unavailable and is excluded from the intended distribution. Ultralytics states that models trained with its tooling are covered by its AGPL licensing policy and includes model weights where applicable in its corresponding-source guidance. [Ultralytics model terms and FAQ](https://www.ultralytics.com/license#frequently-asked-questions) |
| Dataset | Joseph Nelson’s Thermal Dogs and People v1 is declared Public Domain by Roboflow Universe. The full export is stored outside the tracked project files. [Dataset source](https://universe.roboflow.com/joseph-nelson/thermal-dogs-and-people/dataset/1) |
| Documentation and figures | The documentation records the original experiment and the current repository workflows. Historical sample and prediction figures contain attributed dataset imagery. [Figure provenance](../results/README.md) |
| Other dependencies | PyTorch and torchvision use BSD-style terms. Other dependencies retain their respective notices and terms. [PyTorch licence](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE) · [torchvision licence](https://github.com/pytorch/vision/blob/v0.21.0/LICENSE) |

## Corresponding source and release scope

The source candidate includes the Python implementation, training and dataset configurations, dependency versions, the walkthrough notebook, and test code. This is a source-only portfolio distribution. It contains historical metrics and figures, with no packaged executable, model checkpoint, or hosted inference service. The pinned upstream source is identified above.

AGPL-3.0 sections 1 and 4–6 address source and distribution of covered works. Section 13 addresses remote interaction with a modified program. The absence of a checkpoint from a source-only distribution does not establish a breach of the licence text. Ultralytics also applies its own published guidance to fine-tuned checkpoints and calls for model weights where applicable. Whether that guidance requires the unavailable checkpoint or any additional original training material for this particular release remains unresolved. Confirm the scope before publication, and review it again before any future distribution of weights or hosted service. [AGPL-3.0 text](../LICENSE) · [Ultralytics licensing guidance](https://www.ultralytics.com/license)
