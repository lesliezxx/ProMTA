# ProMTA: Modality Coupled Probabilistic Adapter with Text Anchor Guided Foreground Alignment for Medical Image Segmentation

----

## Highlights

![Architecture](Architecture.png)

> Abstract: Text-driven medical image segmentation provides semantic guidance for identifying anatomical structures and lesions, but remains challenging under limited annotations, ambiguous boundaries, and distribution shifts. Existing vision–language methods adapt pre-trained representations through cross-modal fusion, yet their textual guidance can remain insufficiently grounded in the target foreground and deviate from its pre-trained semantic reference. To address these challenges, we propose Modality Coupled Probabilistic Adapter with Text Anchor Guided Foreground Alignment (ProMTA) for medical image segmentation. Specifically, the Modality Coupled Probabilistic Adapter coordinates bounded affine modulation of visual and textual features through low-rank text-to-visual bridges, regulating probabilistic cross-modal interaction while keeping the pre-trained encoders frozen. Foreground alignment pools patch features according to their foreground occupancy in the training mask, constructing an instance-specific visual target to guide adapted text toward the annotated structure. Semantic anchoring further constrains the adapted text using a frozen embedding of the same description, preserving its semantic reference while requiring only the image and text at inference. We evaluate ProMTA on six source datasets—BUSI, Kvasir-SEG, BTMRI, ISIC, EUS, and QaTa-COV19—spanning five imaging modalities and four annotation budgets, together with ten unseen target datasets for out-of-distribution evaluation. ProMTA achieves the highest mean Dice similarity coefficient among the compared methods at all four annotation budgets, reaching 81.47% with 10% of the training data, 88.99% with full supervision, and 79.25% across the unseen targets, with 19.292M trainable parameters. The code is available at https://github.com/lesliezxx/ProMTA.

## Main Contributions

- **New perspective:** Text adaptation is guided by both the annotated foreground and a frozen embedding of the same description, connecting target-specific visual evidence with a stable semantic reference.
- **Novel paradigm:** The Modality Coupled Probabilistic Adapter coordinates bounded affine modulation of visual and textual features through low-rank text-to-visual bridges while keeping the pre-trained encoders frozen.
- **High performance:** ProMTA is evaluated on six source datasets at four annotation budgets and ten unseen target datasets. It reaches 81.47% mean DSC with 10% training data, 88.99% with full supervision, and 79.25% on unseen targets, with 19.292M trainable parameters.

----

## Installation

Create a Python 3.10 environment and install the dependencies. Install a PyTorch build compatible with your CUDA setup before using the CUDA configurations.

```bash
conda create -y -n promta python=3.10
conda activate promta
python -m pip install -r requirements.txt
```

The UniMedCLIP ViT-B/16 checkpoint is loaded from the [MedCLIPSeg model repository](https://huggingface.co/TahaKoleilat/MedCLIPSeg) and cached as `checkpoints/unimed_clip_vit_b16.pt`. The BiomedBERT tokenizer and text model are loaded through Hugging Face.

## Data preparation

Prepare the six source datasets: BUSI, Kvasir-SEG, BTMRI, ISIC, EUS, and QaTa-COV19. Their configuration names are `BUSI`, `Kvasir`, `BTMRI`, `ISIC`, `EUS`, and `Covid19`, respectively. The ten unseen targets are BUSBRA, BUSUC, BUID, UDIAT, ColonDB, ClinicDB, CVC300, BKAI, BRISC, and UWaterlooSkinCancer.

Place each dataset under `data/<config-name>/`. For example:

```text
data/BUSI/
├── Train_Folder/{img,label}/
├── Val_Folder/{img,label}/
├── Test_Folder/{img,label}/
└── Prompts_Folder/
    ├── Train_text.xlsx
    ├── Val_text.xlsx
    ├── Test_text_original.xlsx
    ├── Train_text_10.xlsx
    ├── Val_text_10.xlsx
    ├── Train_text_25.xlsx
    ├── Val_text_25.xlsx
    ├── Train_text_50.xlsx
    └── Val_text_50.xlsx
```

Prompt spreadsheets must contain the `Image`, `Ground Truth`, and `Description` columns. For 10%, 25%, and 50% training, use the corresponding supplied prompt spreadsheets. Adjust dataset paths in `configs/` if your files are stored elsewhere.

----

## Training and Evaluation

Run all commands from the repository root. The source-domain script trains the model, evaluates the final `latest` checkpoint, and writes DSC/NSD results.

### Training

```bash
# BUSI, full training set, seed 666
bash scripts/run_id.sh BUSI 100 runs 666

# Kvasir-SEG, 10% training set, seed 666
bash scripts/run_id.sh Kvasir 10 runs 666
```

### Evaluation

Use the source checkpoint for direct evaluation on an unseen target without target-domain training:

```bash
# BUSI -> BUID; reuse the BUSI checkpoint in runs/
bash scripts/run_ood.sh BUSI BUID runs 666
```

The supported source-to-target pairs are BUSI → BUSBRA/BUSUC/BUID/UDIAT, Kvasir → ColonDB/ClinicDB/CVC300/BKAI, BTMRI → BRISC, and ISIC → UWaterlooSkinCancer.

## Acknowledgements

Our code is based on [MedCLIPSeg](https://github.com/IMPACT-L/MedCLIPSeg).
