# Historical experiment evidence

[Structured results](historical_metrics.json) transcribes the saved outputs of Shankar Tikaram’s original notebook, `yolo.ipynb`. Cell numbers count every notebook cell from one, including Markdown. The JSON records the original notebook and figure SHA-256 digests.

| Evidence | Notebook cell | Interpretation |
|---|---:|---|
| Model and training log | 17, 19 | YOLOv8s transfer learning, Colab runtime, and training parameters |
| Test validator output | 21, 31 | Both evaluations of `best.pt` used the 20-image test split and report the same detection metrics |
| Detailed metrics | 32 | Per-class AP and class means. Overall F1 is the harmonic mean of mean precision and mean recall. |
| [Labeled samples](../assets/training-samples.png) | 15 | Source dataset annotations |
| [Test predictions](../assets/test-predictions.png) | 23 | Six saved predictions at confidence 0.30. The original display may swap red and blue channels. |
| [Training curves](../assets/training-curves.png) | 25 | Original training and validation curves across 13 epochs |
| Run directory listing | 29 | Evidence that Colab created checkpoints and other run files |

IoU is the area of intersection divided by the area of union for two boxes. Precision measures the share of detections that match, and recall measures the share of labeled objects detected at the operating point. AP summarizes a class’s precision–recall curve. mAP averages AP across classes, and mAP@0.5:0.95 also averages over ten IoU thresholds.

The confidence threshold of 0.30 applies to the saved prediction examples. The two test validator calls did not specify a threshold. Their saved timings vary and describe the original Tesla T4 runs. Local model latency remains unmeasured.

The reported metrics come from Ultralytics’ built-in validator. The original notebook also contained a separate custom matrix that paired class IDs by list order without checking box overlap. Its counts and derived accuracy are unsuitable for object detection evaluation. The current workflow delegates matching and confusion-matrix generation to the built-in validator. The original trained checkpoint, standalone validator plots, and run CSV were unavailable. Real-model evaluation and inference remain unverified. [Pinned detection metrics implementation](https://github.com/ultralytics/ultralytics/blob/v8.3.235/ultralytics/utils/metrics.py)
