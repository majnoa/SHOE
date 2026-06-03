"""
SHOE mAP Evaluator

Computes per-class and mean Average Precision (mAP) for HOI predictions
using soft, synset-similarity-weighted labels and the pocket DetectionAPMeter.
"""

import pandas as pd
import torch
from pocket.utils import DetectionAPMeter
from ast import literal_eval
from collections import defaultdict
import sys
import argparse
import os
import logging
import multiprocessing
from tqdm import tqdm


# CLI

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate soft mAP for HOI predictions."
    )
    parser.add_argument("--pred_csv",   required=True,  help="Path to the prediction CSV file")
    parser.add_argument("--output_log", required=True,  help="Path to save the log (e.g., log/eval.log)")
    parser.add_argument("--iou_thresh", type=float, default=0.5,  help="Minimum IoU for a valid match (default: 0.5)")
    parser.add_argument("--algorithm",  default="11P",  choices=["11P", "AUC"], help="AP algorithm (default: 11P)")
    return parser.parse_args()



# Logging 
def setup_logging(log_path: str) -> logging.Logger:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger("shoe_map")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(message)s")

    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# Data loading helpers

def load_similarity_dicts(verb_csv: str, obj_csv: str):
    """Return (verb_sim, obj_sim) lookup dicts keyed by (synset_1, synset_2)."""
    verb_df = pd.read_csv(verb_csv, low_memory=False)
    obj_df  = pd.read_csv(obj_csv,  low_memory=False)

    def _build(df):
        return {
            (row["synset_1"], row["synset_2"]): row["mean_score"] / 4.0
            for _, row in df.iterrows()
        }

    return _build(verb_df), _build(obj_df)


def load_synset_mappings(verb_csv: str, obj_csv: str):
    """Return (verb_mapping, obj_mapping) dicts: surface_form -> synset string."""
    verb_mapping = (
        pd.read_csv(verb_csv)
        .set_index("original_verb")["synset"]
        .to_dict()
    )
    obj_mapping = {
        k.strip().lower().replace(" ", "_"): v
        for k, v in pd.read_csv(obj_csv).set_index("Object")["Synset"].items()
    }
    return verb_mapping, obj_mapping


def load_ground_truth(gt_csv: str):
    gt_df = pd.read_csv(gt_csv)
    gt_df["human_box"]  = gt_df["human_box"].apply(literal_eval)
    gt_df["object_box"] = gt_df["object_box"].apply(literal_eval)
    return gt_df


def load_predictions(pred_csv: str):
    df = pd.read_csv(pred_csv)
    df["human_box"]  = df["human_box"].apply(lambda x: list(map(float, literal_eval(x))))
    df["object_box"] = df["object_box"].apply(lambda x: list(map(float, literal_eval(x))))
    return df



# Geometry & similarity

def _iou_torch(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    xA = torch.max(box1[0], box2[0]);  yA = torch.max(box1[1], box2[1])
    xB = torch.min(box1[2], box2[2]);  yB = torch.min(box1[3], box2[3])
    inter = (xB - xA).clamp(0) * (yB - yA).clamp(0)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter + 1e-6)


def box_iou_min(gt_h, gt_o, pred_h: torch.Tensor, pred_o: torch.Tensor) -> float:
    gt_h_t = torch.tensor(gt_h, dtype=torch.float32)
    gt_o_t = torch.tensor(gt_o, dtype=torch.float32)
    return float(min(_iou_torch(gt_h_t, pred_h), _iou_torch(gt_o_t, pred_o)))


def get_similarity(s1, s2, sim_map: dict) -> float:
    if s1 is None or s2 is None:
        return 0.0
    if s1 == s2:
        return 1.0
    return sim_map.get((s1, s2), sim_map.get((s2, s1), 0.0))



# String helpers

def normalize_object(obj: str) -> str:
    return obj.strip().lower().replace(" ", "_")


def _replace_spaces_preserve_a_an(text: str) -> str:
    """Replace spaces in verb/object tokens but keep ' a/an ' as a delimiter."""
    text = text.replace(" a/an ", " __A__ ")
    text = text.replace(" ", "_")
    text = text.replace("___A___", " a/an ")  
    return text


# Precompute unmatched-prediction fallback class

def build_fp_class_lookup(
    pred_verb_obj_pairs: set,
    ao_to_idx: dict,
    verb_mapping: dict,
    obj_mapping: dict,
    verb_sim: dict,
    obj_sim: dict,
) -> dict:
    """
    Precompute best-matching GT class for every unique (pred_verb, pred_obj)
    surface-form pair that appears in the prediction file.

    Keying on surface forms keeps the table small (~1-2K pairs x 600 classes),
    regardless of how many synsets each prediction carries.

    Returns: dict[(pred_verb, pred_obj)] -> best_class_id
    """
    gt_syn_classes = []
    for ao_str, class_id in ao_to_idx.items():
        try:
            gt_verb, gt_obj = ao_str.split(" a/an ")
            gt_verb_syn = verb_mapping.get(gt_verb)
            gt_obj_syn  = obj_mapping.get(normalize_object(gt_obj))
            gt_syn_classes.append((gt_verb_syn, gt_obj_syn, class_id))
        except Exception:
            continue

    lookup = {}
    for pred_verb, pred_obj in pred_verb_obj_pairs:
        pred_verb_syn = verb_mapping.get(pred_verb)
        pred_obj_syn  = obj_mapping.get(normalize_object(pred_obj))

        best_score    = -1.0
        best_class_id = 0
        for gt_verb_syn, gt_obj_syn, class_id in gt_syn_classes:
            v_sim = get_similarity(pred_verb_syn, gt_verb_syn, verb_sim)
            o_sim = get_similarity(pred_obj_syn,  gt_obj_syn,  obj_sim)
            sim   = (v_sim + o_sim) / 2.0
            if sim > best_score:
                best_score    = sim
                best_class_id = class_id
        lookup[(pred_verb, pred_obj)] = best_class_id

    return lookup



# Per-image evaluation

def evaluate_image(
    image_id: str,
    gts: list,
    pred: dict,
    ao_to_idx: dict,
    verb_mapping: dict,
    obj_mapping: dict,
    verb_sim: dict,
    obj_sim: dict,
    fp_class_lookup: dict,
    iou_thresh: float,
    log,
):
    """
    Match GT annotations to predictions, return (scores, interactions, labels)
    tensors suitable for DetectionAPMeter.append().
    """
    boxes_h = torch.tensor(pred["h_boxes"], dtype=torch.float32)
    boxes_o = torch.tensor(pred["o_boxes"], dtype=torch.float32)
    scores  = torch.tensor(pred["ho_scores"], dtype=torch.float32)
    pred_ao_labels = pred["ao_names"]
    num_preds = len(scores)

    labels       = torch.full((num_preds,), float("nan"))
    interactions = torch.full((num_preds,), float("nan"))
    matched_preds: set = set()

   
    for gt_idx, (gt_ao_label, gt_h, gt_o) in enumerate(gts):
        gt_verb, gt_obj = gt_ao_label.split(" a/an ")
        gt_verb_syn = verb_mapping.get(gt_verb)
        gt_obj_syn  = obj_mapping.get(normalize_object(gt_obj))
        gt_class_id = ao_to_idx[_replace_spaces_preserve_a_an(gt_ao_label)]

        log.debug(f"\n GT [{image_id}] #{gt_idx} → {gt_verb} a/an {gt_obj} (class {gt_class_id})")

        candidates = []

        for i in range(num_preds):
            iou_score = box_iou_min(gt_h, gt_o, boxes_h[i], boxes_o[i])
            if iou_score < iou_thresh:
                continue

            try:
                pred_verb, pred_obj = pred_ao_labels[i].split(" a/an ")
                pred_verb_syn = verb_mapping.get(pred_verb)
                pred_obj_syn  = obj_mapping.get(normalize_object(pred_obj))

                v_sim = get_similarity(pred_verb_syn, gt_verb_syn, verb_sim)
                o_sim = get_similarity(pred_obj_syn,  gt_obj_syn,  obj_sim)
                sim   = (v_sim + o_sim) / 2.0

                log.debug(
                    f"      Pred #{i}: {pred_verb} a/an {pred_obj} "
                    f"| sim={sim:.3f} | IoU={iou_score:.3f}"
                )
                candidates.append((sim, i, float(scores[i]), iou_score))

            except Exception as e:
                log.debug(f"      Could not parse prediction '{pred_ao_labels[i]}': {e}")
                continue

        if candidates:
            # Sort: highest similarity first; break ties by unmatched status, then confidence
            candidates.sort(key=lambda x: (-x[0], x[1] in matched_preds, -x[2]))
            best_sim, best_pred_idx, _, _ = candidates[0]

            log.debug(
                f"    Best match: pred #{best_pred_idx} "
                f"| sim={best_sim:.3f} | conf={scores[best_pred_idx]:.3f}"
            )
            interactions[best_pred_idx] = gt_class_id
            labels[best_pred_idx]       = best_sim
            matched_preds.add(best_pred_idx)
        else:
            log.debug(f"    No valid match found for GT #{gt_idx}")

    # ---- Unmatched predictions → FP with label 0.0 ----
    # Uses precomputed fp_class_lookup instead of iterating over all classes.
    for i in range(num_preds):
        if not torch.isnan(labels[i]):
            continue

        try:
            pred_verb, pred_obj = pred_ao_labels[i].split(" a/an ")
            pred_verb_syn = verb_mapping.get(pred_verb)
            pred_obj_syn  = obj_mapping.get(normalize_object(pred_obj))

            pred_verb_key = pred_verb.strip()
            pred_obj_key  = normalize_object(pred_obj)
            best_class_id = fp_class_lookup.get((pred_verb_key, pred_obj_key), 0)

            interactions[i] = best_class_id
            labels[i]       = 0.0

            log.debug(
                f"\n Unmatched Pred #{i}: {pred_verb} a/an {pred_obj} "
                f"→ class {best_class_id} | label=0.0"
            )

        except Exception as e:
            interactions[i] = 0
            labels[i]       = 0.0
            log.debug(
                f"\n Could not parse unmatched pred '{pred_ao_labels[i]}' "
                f"on {image_id}: {e}"
            )

    return scores, interactions.to(torch.long), labels



def main():
    args = parse_args()
    log  = setup_logging(args.output_log)

    tqdm.write("Loading similarity tables...")
    verb_sim, obj_sim = load_similarity_dicts(
        "annotations/verb_shoe_scores.csv",
        "annotations/object_shoe_scores.csv",
    )

    tqdm.write("Loading synset mappings...")
    verb_mapping, obj_mapping = load_synset_mappings(
        "annotations/hico_verbs_with_synsets.csv",
        "annotations/hico_objects_with_synsets.csv",
    )

    tqdm.write("Loading ground truth...")
    gt_df = load_ground_truth("annotations/anno_bbox.csv")

    all_ao    = sorted(set(gt_df["verb"] + " a/an " + gt_df["object"]))
    ao_to_idx = {ao: i for i, ao in enumerate(all_ao)}
    num_classes = len(ao_to_idx)

    num_gt    = torch.zeros(num_classes, dtype=torch.int)
    gt_lookup = defaultdict(list)
    for _, row in gt_df.iterrows():
        ao = f"{row['verb']} a/an {row['object']}"
        if ao in ao_to_idx:
            class_idx = ao_to_idx[ao]
            num_gt[class_idx] += 1
            gt_lookup[row["image_filename"]].append((ao, row["human_box"], row["object_box"]))

    tqdm.write("Loading predictions...")
    df = load_predictions(args.pred_csv)

    # Build per-image prediction dict
    predictions = defaultdict(lambda: {"h_boxes": [], "o_boxes": [], "ao_names": [], "ho_scores": []})
    for _, row in df.iterrows():
        img = row["image"]
        predictions[img]["h_boxes"].append(row["human_box"])
        predictions[img]["o_boxes"].append(row["object_box"])
        predictions[img]["ao_names"].append(f"{row['verb']} a/an {row['object']}")
        predictions[img]["ho_scores"].append(float(row["score"]))

    tqdm.write("Precomputing FP class lookup table...")
    unique_verb_obj_pairs = set(
        zip(df["verb"].str.strip(), df["object"].str.strip().str.lower().str.replace(" ", "_"))
    )
    fp_class_lookup = build_fp_class_lookup(
        unique_verb_obj_pairs,
        ao_to_idx, verb_mapping, obj_mapping, verb_sim, obj_sim,
    )

    tqdm.write(
        f"GT images: {len(gt_lookup)} | Pred images: {len(predictions)} "
        f"| Classes: {num_classes}\n"
    )
    log.info(
        f"GT images: {len(gt_lookup)} | Pred images: {len(predictions)} "
        f"| Classes: {num_classes}\n"
    )

    meter = DetectionAPMeter(
        num_classes, nproc=1,
        num_gt=num_gt.tolist(),
        algorithm=args.algorithm,
    )

    eval_images = [img for img in predictions if img in gt_lookup]

    for image_id in tqdm(eval_images, desc="Evaluating", unit="img"):
        pred = predictions[image_id]
        gts  = gt_lookup[image_id]

        if not gts or not pred["h_boxes"]:
            continue

        scores, interactions, labels = evaluate_image(
            image_id, gts, pred,
            ao_to_idx, verb_mapping, obj_mapping, verb_sim, obj_sim,
            fp_class_lookup=fp_class_lookup,
            iou_thresh=args.iou_thresh,
            log=log,
        )
        meter.append(scores, interactions, labels)

    # Results 
    tqdm.write("\nGenerating AP results...")
    log.info("\nGenerating AP results...")
    ap = meter.eval()

    log.info("\nPer-class AP:")
    for ao, idx in ao_to_idx.items():
        log.info(f"  {ao:30s}: AP={ap[idx]:.4f} | #GT={num_gt[idx].item()}")

    mean_ap = float(ap.mean())

    tqdm.write(f"\nmAP = {mean_ap:.4f}")
    tqdm.write(f"Log saved to: {args.output_log}")
    log.info(f"\nmAP = {mean_ap:.4f}")
    log.info(f"Log saved to: {args.output_log}")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
