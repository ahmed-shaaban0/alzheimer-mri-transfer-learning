# Alzheimer MRI Staging with Transfer Learning and Grad-CAM

[![tests](https://github.com/ahmed-shaaban0/alzheimer-mri-transfer-learning/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmed-shaaban0/alzheimer-mri-transfer-learning/actions/workflows/tests.yml)

How far do ImageNet features carry over to brain MRI, and what changes inside the network when you fine-tune it?

Three pretrained CNNs are compared as frozen feature extractors on a four-class dementia dataset. The best one is then fine-tuned in two stages and inspected with a from-scratch Grad-CAM.

![Fine-tuning curves](assets/finetune_curves.png)

## Results

All numbers come from the executed [notebook](notebooks/alzheimer_mri_transfer_learning.ipynb) (Colab T4, seed 42, 744 test images). The write-up is in [docs/paper.pdf](docs/paper.pdf).

**Frozen backbone, new head only (10 epochs)**

| Model | Test acc | Macro-F1 | Best val macro-F1 | Train time | Latency (batch 1) |
|---|---|---|---|---|---|
| ResNet-50 | **0.598** | **0.428** | 0.465 | 181 s | **7.8 ms** |
| DenseNet-121 | 0.569 | 0.393 | **0.487** | 163 s | 17.6 ms |
| GoogLeNet | 0.523 | 0.358 | 0.397 | **139 s** | 8.7 ms |

DenseNet-121 was selected on validation macro-F1, not on test accuracy.

**Fine-tuning DenseNet-121**

| Stage | Trainable params | Test acc | Macro-F1 | Train time |
|---|---|---|---|---|
| Frozen | 4,100 | 0.569 | 0.393 | 163 s |
| Last dense block | 2,164,228 | 0.854 | 0.820 | 267 s |
| Whole network | 6,957,956 | **0.932** | **0.948** | 444 s |

**What Grad-CAM shows (mean over the whole test set)**

| Heat-map statistic | Frozen | Fine-tuned |
|---|---|---|
| Heat that falls on brain tissue | 66.5 % | 70.2 % |
| Image area with heat ≥ 0.5 | 36.0 % | 26.2 % |
| Heat in the hottest 10 % of pixels | 20.4 % | 26.3 % |

Attention becomes tighter and moves toward tissue, but the shift is modest, and some misclassified scans also have a tight focus. A sharp map is not proof of a correct reason.

![Grad-CAM maps before and after fine-tuning](assets/gradcam_grid.png)

*Left: scan. Middle: frozen model. Right: fine-tuned model. Green titles are correct predictions; the last row is a scan both models got wrong.*

<p align="center"><img src="assets/confusion_matrix.png" width="420" alt="Confusion matrix of the fine-tuned model"></p>

## Read this before trusting the 93 %

- **Possible subject leakage.** The dataset ships 2-D slices with no subject identifiers, so the split is by image. Slices of one person can land in both training and test sets, which inflates accuracy. A subject-level split is needed before any clinical claim.
- **Tiny minority class.** `Moderate_Demented` has 64 images in total and 9 in the test set. Its perfect F1 means little.
- **One seed.** Repeated runs were not averaged, so small differences between models are not conclusive.

This is coursework for learning purposes and not a diagnostic tool.

## Method

1. **Data.** [`Falah/Alzheimer_MRI`](https://huggingface.co/datasets/Falah/Alzheimer_MRI): 6,400 grayscale 128×128 slices. At most 2,000 per class, then a stratified 70/15/15 split (3,472 / 744 / 744).
2. **Preprocessing.** Resize to 224, replicate to three channels, ImageNet normalisation. Training adds ±10° rotation and horizontal flips. No intensity jitter, because tissue contrast is the signal.
3. **Training.** AdamW, learning rate 1e-3 for the head and 1e-4 for the backbone, early stopping on validation macro-F1. BatchNorm layers of frozen blocks stay in `eval()` mode.
4. **Grad-CAM.** Forward and backward hooks on the last dense block, in [`src/gradcam.py`](src/gradcam.py).

## Run it

Open the notebook in Colab with a GPU runtime and run all cells. It downloads the dataset itself.

```bash
pip install -r requirements.txt
pytest          # Grad-CAM is tested on a network whose correct heat-map is known
```

## Credits

Team project (3 students) for *Selected Topics in AI*, Cairo University, December 2026. My part: the ResNet-50 experiments, the Grad-CAM implementation, and the analysis (jointly).

## References

He et al., *Deep Residual Learning*, CVPR 2016 · Huang et al., *Densely Connected Convolutional Networks*, CVPR 2017 · Szegedy et al., *Going Deeper with Convolutions*, CVPR 2015 · Selvaraju et al., *Grad-CAM*, ICCV 2017
