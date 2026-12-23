# Brain Tumour Segmentation on Multiparametric MRI

A 3D SegResNet (PyTorch + MONAI) that outlines brain tumours voxel by voxel in four-sequence MRI. It is trained and tested on the Medical Segmentation Decathlon brain tumour set (484 patients, derived from BraTS 2016–2017). All training ran on a laptop CPU, without a GPU.

![Best, median and worst test patients](figures/test_examples.png)

## Results

Scored on **97 test patients** that played no part in training, checkpoint selection or tuning. Dice is computed at the original 1 mm resolution, with 95% bootstrap confidence intervals.

| Region | Mean Dice [95% CI] | Median Dice | Median HD95 (mm) | Patients with Dice ≥ 0.90 |
|---|---|---|---|---|
| Whole tumour (WT) | **0.892** [0.876, 0.907] | 0.922 | 4.1 | 59 of 97 |
| Tumour core (TC) | **0.819** [0.786, 0.848] | 0.881 | 5.2 | 38 of 97 |
| Enhancing tumour (ET) | **0.741** [0.685, 0.792] | 0.857 | 3.0 | 21 of 97 |
| Mean of the three | **0.817** [0.787, 0.844] | | | |

- The typical patient is segmented closely: median whole-tumour Dice is 0.92, and the predicted boundary lies about 4 mm from the expert outline.
- Mean Dice is pulled down by a few very small tumours and by four test patients who have no enhancing tumour. The model predicts a little ET in each of those four, so each scores 0 for that region.
- Plain voxel accuracy is not reported. Tumour is only 1–2% of the volume, so labelling everything as healthy would already score about 99%.

For context, leading BraTS challenge entries report roughly 0.90–0.93 WT, 0.85–0.89 TC and 0.80–0.88 ET. Those use GPU ensembles of full-resolution models and different test sets, so the comparison is only indicative.

### How each step contributed (test mean Dice)

| Setting | Mean Dice |
|---|---|
| Stage 1 (2 mm network), single pass | 0.793 |
| Stage 1 + test-time augmentation + thresholds tuned on validation | 0.806 |
| Stages 1 + 2 averaged | 0.817 |
| **+ post-processing (final)** | **0.817** |

Post-processing barely moves Dice, but it removes stray false-positive islands far from the tumour. That cuts the mean whole-tumour HD95 (the 95th-percentile boundary distance) from 13.0 to 9.2 mm.

## Method

| Part | What it does |
|---|---|
| **Data** | MSD `Task01_BrainTumour`: FLAIR, T1w, T1-Gd and T2w; 484 annotated patients; fixed random split of 339 train, 48 validation and 97 test patients |
| **Preprocessing** | Crop to the brain, z-score each sequence over brain voxels, average down to 2 mm while keeping partial-volume label targets |
| **Model** | SegResNet (Myronenko, 2018): 16 initial filters, 4.7 M parameters, 3 sigmoid outputs (WT, TC, ET overlap) |
| **Stage 1** | Whole brain at 2 mm, 100 epochs (about 28 h on CPU). Soft Dice + BCE loss, AdamW, cosine learning-rate schedule, rotation/scale/flip/intensity augmentation |
| **Stage 2** | Fine-tuned at 1 mm on 96³ patches, half of them centred on tumour, for 16 epochs (about 12 h). Sliding-window inference |
| **Inference** | Mirror-flip test-time augmentation; the probability maps of the two stages are averaged |
| **Decisions** | Per-region thresholds, minimum ET size and the choice of final model are all made on validation. Each setting is picked from a stable *plateau* of the grid (each cell averaged with its neighbours), not from one lucky value |
| **Post-processing** | Nested regions (ET ⊆ TC ⊆ WT); whole-tumour components smaller than 0.2× the largest are removed. Tuned on validation only |
| **Metrics** | Dice and HD95 per patient and region at 1 mm, using the BraTS rules for empty masks; bootstrap 95% confidence intervals over patients |

![Training curves](figures/training_curves.png)

### A label-mapping trap worth knowing

MONAI's `ConvertToMultiChannelBasedOnBratsClasses` assumes the BraTS 2018+ label codes (1 = necrosis, 2 = oedema, 4 = enhancing). The Decathlon release uses **1 = oedema, 2 = non-enhancing tumour, 3 = enhancing tumour**. Applying that transform to this data silently gives an empty enhancing-tumour channel. The notebook checks the mapping against the images instead: enhancing tumour must be the brightest tissue on T1-Gd.

![Label semantics](figures/label_semantics.png)

## Honest evaluation

- The test set was not used for any choice: thresholds, checkpoint, model and post-processing were all chosen on validation.
- The test set was scored twice: once before post-processing was added and once after. Both results are reported in the notebook.
- **Open weakness: patients without enhancing tumour.** The validation set has no example of this error, so a minimum-ET-size rule cannot be tuned on it. The notebook includes a post-hoc table showing the trade-off on the test set. No value from that table was adopted, because choosing one would turn the test set into a tuning set. The proper fix is a cross-validated ensemble, which would give out-of-sample predictions for all 12 such patients in the dataset.

![Dice versus tumour size](figures/dice_vs_volume.png)

## Repository contents

```
brain_tumor_segmentation_monai.ipynb   full pipeline, executed, with all outputs
figures/                               figures produced by the notebook
results/
  summary.json                         headline numbers, chosen settings, validation tables
  test_final.csv                       per-patient test scores, final setting
  test_nopp.csv                        same model without post-processing
  test_stage1.csv, test_single.csv     stage-1 baselines
weights/
  stage1_segresnet_2mm.pt              best stage-1 checkpoint (state_dict)
  stage2_segresnet_1mm.pt              best stage-2 checkpoint (state_dict)
requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook brain_tumor_segmentation_monai.ipynb
```

- The notebook downloads the dataset (7.6 GB) from the MONAI mirror, verifies its MD5 checksum and extracts it to `data/`.
- Everything it computes is cached in `mri_cache/`: preprocessed volumes, checkpoints, probability maps and scores. An interrupted run resumes where it stopped.
- Training from scratch takes about 40 hours on a 4-thread CPU. A GPU is used automatically if one is available.

### Using the trained weights

```python
import torch
from monai.networks.nets import SegResNet

model = SegResNet(spatial_dims=3, blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16,
                  in_channels=4, out_channels=3, dropout_prob=0.2)
model.load_state_dict(torch.load("weights/stage2_segresnet_1mm.pt", map_location="cpu"))
model.eval()
# input: (1, 4, D, H, W), sequences in the order FLAIR, T1w, T1-Gd, T2w, cropped to the brain
# and z-scored over brain voxels; output: sigmoid probabilities for WT, TC, ET
```

The stage-1 weights expect 2 mm input (1 mm volumes averaged 2×2×2). The stage-2 weights expect 1 mm input and are meant for sliding-window inference on 96³ windows. The thresholds and post-processing settings are in `results/summary.json`.

The notebook retrains unless its own resumable checkpoints (`mri_cache/training/last.pt`, `mri_cache/finetune/last.pt`) exist. The weights here are for inference and inspection; they are not resume points.

## Limitations

- One network, one random split and one dataset: no external test cohort and no cross-validation.
- A CPU compute budget: a 2 mm first stage and only 16 epochs at full resolution.
- The labels come from BraTS 2016–2017 and contain annotation noise that caps achievable agreement.
- **Not a clinical tool.** This is a methods and benchmark exercise. Nothing here is validated for patient care.

## Licence

- **Code** (the notebook): MIT; see [LICENSE](LICENSE).
- **Trained weights, figures and result files:** derived from the Decathlon data and released under **CC BY-SA 4.0**; see [weights/LICENSE](weights/LICENSE).
- **The MRI data** is not included. It is distributed by the Medical Segmentation Decathlon under CC BY-SA 4.0.

## References

- Antonelli, M., et al. (2022). The Medical Segmentation Decathlon. *Nature Communications*, 13, 4128.
- Simpson, A. L., et al. (2019). A large annotated medical image dataset for the development and evaluation of segmentation algorithms. arXiv:1902.09063.
- Menze, B. H., et al. (2015). The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). *IEEE TMI*, 34(10), 1993–2024.
- Bakas, S., et al. (2017). Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features. *Scientific Data*, 4, 170117.
- Myronenko, A. (2019). 3D MRI brain tumor segmentation using autoencoder regularization. *BrainLes 2018*, LNCS 11384, 311–320.
- Isensee, F., et al. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18, 203–211.
- MONAI Consortium (2020–). MONAI: Medical Open Network for AI. https://monai.io

**Author:** Arjohn Calig-onan
