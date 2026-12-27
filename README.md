# Brain Tumor MRI Classification (PyTorch)

Undergraduate graduation thesis project comparing **ResNet50** (baseline) and **EfficientNet-B0** for 4-class brain tumor MRI classification (`glioma`, `meningioma`, `notumor`, `pituitary`), supplemented with **Grad-CAM** visual explanations.

## Dataset & Preprocessing
- **Source:** Kaggle Brain Tumor MRI Dataset (7,200 images across 4 balanced classes)
- **Split Strategy:** Combined original folders and performed a stratified **70% / 15% / 15%** split (`SEED=42`), saved as reusable CSVs (`train.csv`: 5,040, `val.csv`: 1,080, `test.csv`: 1,080).
- **Duplicate Check (MD5 Hash):** Found `27` exact duplicates between Train & Test, `44` between Train & Val, and `8` between Val & Test. Noted as a dataset limitation alongside missing patient-ID metadata.
- **Transforms:**
  - `Grayscale(num_output_channels=3)` conversion for ImageNet-pretrained backbones.
  - **Train only:** `RandomResizedCrop(224)`, `RandomHorizontalFlip(p=0.5)`, `RandomRotation(15)`.
  - **Val / Test:** `Resize((224, 224))` + ImageNet normalization.

## Training Configuration
- **Framework:** PyTorch 2.x, `torchvision`, `timm`, `pytorch-grad-cam`
- **Optimizer:** `AdamW` (`lr=1e-4`, `weight_decay=1e-4`)
- **Scheduler:** `ReduceLROnPlateau` (monitoring Validation Macro F1)
- **Regularization:** `Dropout(0.3)` in classifier head
- **Epochs:** 15 (best checkpoint selected by Validation Macro F1; EfficientNet-B0 achieved its lowest Val Loss at Epoch 9, while the best Val Macro F1 checkpoint was saved at Epoch 15)

## Model Comparison (Test Set — 1,080 Images)

### Overall Performance & Efficiency
| Model | Accuracy | Macro F1 | Macro AUC-ROC | Model Size (MB) | Avg. Epoch Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet50 (Baseline)** | 0.9870 | 0.9870 | 0.9992 | 90.01 MB | 60.62 s |
| **EfficientNet-B0** | 0.9806 | 0.9806 | 0.9990 | 15.59 MB | 41.15 s |

### Per-Class F1-Score Breakdown (8 Rows: 4 Classes × 2 Models)
| Model | Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ResNet50** | glioma | 0.9886 | 0.9667 | 0.9775 | 270 |
| **ResNet50** | meningioma | 0.9743 | 0.9815 | 0.9779 | 270 |
| **ResNet50** | notumor | 0.9926 | 1.0000 | 0.9963 | 270 |
| **ResNet50** | pituitary | 0.9926 | 1.0000 | 0.9963 | 270 |
| **EfficientNet-B0** | glioma | 0.9703 | 0.9667 | 0.9685 | 270 |
| **EfficientNet-B0** | meningioma | 0.9599 | 0.9741 | 0.9669 | 270 |
| **EfficientNet-B0** | notumor | 0.9926 | 0.9926 | 0.9926 | 270 |
| **EfficientNet-B0** | pituitary | 1.0000 | 0.9889 | 0.9944 | 270 |

## Key Findings & Limitations
- **Accuracy vs. Efficiency Trade-off:** The performance gap is only **7 errors out of 1,080 test images** (14 vs. 21). EfficientNet-B0 is **~5.8× smaller** (15.59 MB vs. 90.01 MB) and **~32% faster per epoch** (41.15 s vs. 60.62 s).
- **Glioma vs. Meningioma Confusion:** Both models concentrated the majority of their errors between `glioma` and `meningioma` (10 of 14 errors for ResNet50; 14 of 21 errors for EfficientNet-B0). Both achieved identical recall on `glioma` (`0.9667`), while ResNet50 distinguished `meningioma` slightly better (`0.9779` vs. `0.9669`).
- **Overfitting Observation:** Both models showed mild late-epoch overfitting where training loss approached ~0.01 while validation loss plateaued (`~0.07` for ResNet50, `~0.09–0.11` for EfficientNet-B0 after Epoch 9).
- **Grad-CAM Layer Comparison:** Evaluated `conv_head`, `blocks[-1]`, and `bn2` for EfficientNet-B0 against `layer4` for ResNet50 on both correct and misclassified samples. While both models often localize lesions accurately (even on misclassified `glioma`→`meningioma` cases), some `glioma`/`meningioma` examples show off-target activations and `notumor` images occasionally exhibit corner/background heat on `conv_head`/`blocks[-1]`. ResNet50 (`layer4`) and EfficientNet-B0 (`bn2`) produced cleaner, more centered heatmaps.
- **Dataset Limitations:** MD5 hash checking revealed exact duplicate images across splits (27 Train–Test, 44 Train–Val, 8 Val–Test), and patient-ID metadata is unavailable. Visual inspection of `notumor` images also showed modality/plane variations (axial and sagittal scans, differing contrasts).
- **Future Work:** Optional U-Net segmentation on BraTS data is left as future work.

## Repository Structure
- `01_data_prep.ipynb` — Dataset loading, stratified 70/15/15 split, augmentations, and DataLoader verification.
- `02a_resnet50.ipynb` — ResNet50 fine-tuning, evaluation metrics, and 4×4 confusion matrix.
- `02b_efficientnet.ipynb` — EfficientNet-B0 fine-tuning, loss curve, 4×4 confusion matrix, comparison table, Grad-CAM layer comparison, MD5 duplicate check, and ResNet50 epoch timing.
