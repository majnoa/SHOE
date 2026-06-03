# SHOE - Semantic HOI Open-vocabulary Evaluation

[![CVPR 2026 Workshop](https://img.shields.io/badge/CVPR%202026%20Workshop-GRAIL--V-blue)](https://openaccess.thecvf.com/content/CVPR2026W/GRAIL-V/papers/Noack_SHOE_-_Semantic_HOI_Open-vocabulary_Evaluation_metric_CVPRW_2026_paper.pdf)

This repository contains the official evaluation code for **SHOE** (Semantic HOI Open-vocabulary Evaluation), a metric for Human-Object Interaction (HOI) detection presented at the CVPR 2026 GRAIL-V Workshop.

> **SHOE - Semantic HOI Open-vocabulary Evaluation metric**
> *CVPR 2026 Workshop on Grounding and Reasoning with Vision-Language Models (GRAIL-V)*
> [[Paper]](https://openaccess.thecvf.com/content/CVPR2026W/GRAIL-V/papers/Noack_SHOE_-_Semantic_HOI_Open-vocabulary_Evaluation_metric_CVPRW_2026_paper.pdf)

---

## Overview

Open-vocabulary human–object interaction (HOI) detection is a step towards building scalable systems that generalize to unseen interactions in real-world scenarios and support grounded multimodal systems that reason about human–object relationships.
However, standard evaluation metrics, such as mean Average Precision (mAP), treat HOI classes as discrete categorical labels and fail to credit semantically valid but lexically different predictions (e.g., ``lean on couch`` vs. ``sit on couch``), limiting their applicability for evaluating open-vocabulary predictions that go beyond any predefined set of HOI labels.
We introduce SHOE (Semantic HOI Open-Vocabulary Evaluation), a new evaluation framework that incorporates semantic similarity between predicted and ground-truth HOI labels.
SHOE decomposes each HOI prediction into its verb and object components, estimates their semantic similarity using the average of multiple large language models (LLMs), and combines them into a similarity score to evaluate alignment beyond exact string match.
This enables a flexible and scalable evaluation of both existing HOI detection methods and open-ended generative models using standard benchmarks such as HICO-DET.

Key properties:
- **85.73%** agreement with average human judgments, surpassing inter-annotator agreement (78.61%) and all baseline metrics including direct LLM scoring.
- Compatible with both **structured HOI detectors** and **open-vocabulary VLMs/MLLMs**.
- Supports two evaluation modes: **SHOE mAP** (confidence-ranked, for models with scores) and **SHOE mF1** (confidence-free, for all predictions equally).
- Builds on HICO-DET but generalises. The SHOE similarity tables expand the 600 HICO-DET classes to over **38 million** semantically related HOI labels.

---

## Installation

```bash
# 1. Create and activate conda environment (Python ≥ 3.8)
conda create --name shoe python=3.8
conda activate shoe

# 2. Install PyTorch (adjust cuda version as needed)
conda install pytorch torchvision cudatoolkit=10.2 -c pytorch

# 3. Install pocket (required for SHOE mAP)
git clone https://github.com/fredzzhang/pocket.git
pip install -e pocket

# 4. Install remaining dependencies
pip install pandas numpy scikit-learn matplotlib tqdm scipy
```

---

## Directory Structure

```
.
├── annotations/
│   ├── anno_bbox.csv                 # GT bounding boxes (used by SHOE mAP)
│   ├── single_pair_hoi.csv           # GT HOI pairs (used by SHOE mF1)
│   ├── hico_verbs_with_synsets.csv   # Verb → WordNet synset mapping
│   ├── hico_objects_with_synsets.csv # Object → WordNet synset mapping
│   ├── verb_shoe_scores.csv          # Pre-computed pairwise verb synset similarities
│   └── object_shoe_scores.csv        # Pre-computed pairwise object synset similarities
├── predictions/
│   ├── qwen_predictions.csv          # Example open-vocabulary predictions (mF1)
│   └── LAIN_predictions.csv          # Example closed-set predictions (mAP)
├── log/                              # Output logs (created automatically)
├── f1_soft.py                        # SHOE mF1 evaluator
├── map_soft.py                       # SHOE mAP evaluator
├── shoef1.sh                         # Quick-run example script for SHOE mF1
└── shoemap.sh                        # Quick-run example script for SHOE mAP
```

---

## Usage

Run all commands from the **project root directory**.

### SHOE mAP (confidence-based, category 1 models)

```bash
python map_soft.py \
  --pred_csv   predictions/YOURMODEL_predictions.csv \
  --output_log log/eval_map_lain.log
```

Or simply run the LAIN example test:

```bash
bash shoemap.sh
```

### SHOE mF1 (confidence-free, category 2 models)

```bash
python f1_soft.py \
  --pred_csv   predictions/YOURMODEL_predictions.csv \
  --output_log log/eval_f1_qwen.log
```

Or simply run the qwen example test:

```bash
bash shoef1.sh
```

### Optional flags

| Flag | Default | Description |
|------|---------|-------------|
| `--iou_thresh` | `0.5` | Minimum `min(IoU_human, IoU_object)` for a valid match |
| `--score_thresh` | `0.5` | Minimum prediction confidence to include (mF1 only) |
| `--fp_thresh` | `0.0` | Minimum similarity to attribute an unmatched pred as FP (mF1 only) |
| `--algorithm` | `11P` | AP interpolation: `11P` or `AUC` (mAP only) |

Example:

```bash
python map_soft.py \
  --pred_csv   predictions/LAIN_predictions.csv \
  --output_log log/eval_map_lain.log \
  --iou_thresh 0.5 \
  --algorithm  AUC
```

---

## Prediction CSV Format

Both evaluators expect a CSV with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `image` | str | Image filename, e.g. `HICO_test2015_00000003.jpg` |
| `human_box` | str | Human bounding box as `(x1, y1, x2, y2)` |
| `object_box` | str | Object bounding box as `(x1, y1, x2, y2)` |
| `verb` | str | Predicted verb surface form, e.g. `ride` |
| `object` | str | Predicted object surface form, e.g. `motorcycle` |
| `verb_synsets` | str | Comma-separated WordNet synsets, e.g. `ride.v.01, ride.v.02` |
| `object_synsets` | str | Comma-separated WordNet synsets, e.g. `motorcycle.n.01` |
| `score` | float | Confidence score (required for SHOE mAP; used for filtering in SHOE mF1) |

Open-vocabulary models that do not output a discrete confidence score can use token probabilities as a proxy, as described in the paper.

---

## How SHOE Matching Works

Standard mAP credits a prediction only if its verb and object labels exactly match a GT class. SHOE replaces this binary check with a graded similarity score:

1. **Bounding box filter**: predictions where `min(IoU_human, IoU_object) < iou_thresh` are rejected, following the standard HOI evaluation protocol.
2. **Synset lookup**: verb and object labels are mapped to their WordNet synsets. Similarity scores between synset pairs are retrieved from pre-computed LLM-rated tables (normalised to [0, 1]).
3. **Instance similarity**: `sim(pred, gt) = (verb_sim + obj_sim) / 2` (arithmetic mean with equal weight w = 0.5, as validated by the hyperparameter study in the paper).
4. **Greedy matching**: each GT instance is matched to its highest-similarity unmatched prediction that passes the IoU threshold.
5. **Soft TP / FP / FN**: matched predictions contribute `sim` to TP and `1 − sim` to FP; unmatched predictions count as full FPs; unmatched GTs count as full FNs.
6. **Aggregation**: per-class precision, recall, F1, and AP are computed from the soft counts and averaged across all GT classes to yield SHOE mF1 or SHOE mAP.

For a full derivation see Section 3 of the paper.

---

## Citation

If you use SHOE in your work, please cite:

```bibtex
@InProceedings{Noack_2026_CVPR,
    author    = {Noack, Maja and Lei, Qinqian and Tian, Taipeng and Dong, Bihan and Tan, Robby T. and Chen, Yixin and Young, John and Zhang, Saijun and Wang, Bo},
    title     = {SHOE - Semantic HOI Open-vocabulary Evaluation metric},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2026},
    pages     = {11321-11331}
}
```
