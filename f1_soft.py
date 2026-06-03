"""
SHOE mF1 Evaluator

Computes per-class and mean soft F1 scores for HOI predictions
against ground-truth annotations using WordNet synset similarity.
"""

import pandas as pd
import numpy as np
from ast import literal_eval
from collections import defaultdict
import sys
import argparse
import os
import logging
from tqdm import tqdm



# CLI

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate soft F1 (mF1) for HOI predictions."
    )
    parser.add_argument("--pred_csv",     required=True,  help="Path to the prediction CSV file")
    parser.add_argument("--output_log",   required=True,  help="Path to save the log (e.g., log/eval.log)")
    parser.add_argument("--iou_thresh",   type=float, default=0.5, help="Minimum IoU for a valid match (default: 0.5)")
    parser.add_argument("--score_thresh", type=float, default=0.5, help="Minimum prediction confidence to keep (default: 0.5)")
    parser.add_argument("--fp_thresh",    type=float, default=0.0, help="Minimum similarity to count an unmatched pred as FP (default: 0.0)")
    return parser.parse_args()



# Logging 

def setup_logging(log_path: str) -> logging.Logger:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger("shoe_f1")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(message)s")

    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# Data loading helpers

def load_similarity_dicts(verb_csv: str, obj_csv: str):
    verb_df = pd.read_csv(verb_csv, low_memory=False)
    obj_df  = pd.read_csv(obj_csv,  low_memory=False)

    def _build(df):
        return {
            (row["synset_1"], row["synset_2"]): row["mean_score"] / 4.0
            for _, row in df.iterrows()
        }

    return _build(verb_df), _build(obj_df)


def load_synset_mappings(verb_csv: str, obj_csv: str):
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


def load_predictions(pred_csv: str, score_thresh: float, valid_images: set):
    pred_df = pd.read_csv(pred_csv, low_memory=False)
    if "score" in pred_df.columns:
        pred_df = pred_df[pred_df["score"] >= score_thresh]
    pred_df = pred_df[pred_df["image"].isin(valid_images)]
    pred_df["human_box"]  = pred_df["human_box"].apply(literal_eval)
    pred_df["object_box"] = pred_df["object_box"].apply(literal_eval)
    return pred_df



# Geometry

def _iou(box1, box2) -> float:
    xA = max(box1[0], box2[0]);  yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2]);  yB = min(box1[3], box2[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter + 1e-6)


def box_iou_min(gt_h, gt_o, pred_h, pred_o) -> float:
    return min(_iou(gt_h, pred_h), _iou(gt_o, pred_o))



# Similarity

def get_similarity(s1, s2, sim_map: dict) -> float:
    if s1 is None or s2 is None:
        return 0.0
    if s1 == s2:
        return 1.0
    return sim_map.get((s1, s2), sim_map.get((s2, s1), 0.0))


def max_similarity(gt_syn, pred_syn_list, sim_map: dict) -> float:
    return max(
        (get_similarity(gt_syn, p, sim_map) for p in pred_syn_list),
        default=0.0,
    )


def parse_synsets(raw) -> list:
    return [s.strip() for s in str(raw).split(",") if s.strip()]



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

    Keying on surface forms (not synset cross-products) keeps the table small:
    ~1-2K unique pairs x 600 classes = ~1M lookups, done once up front.

    Returns: dict[(pred_verb, pred_obj)] -> (best_class_id, best_score)
    """
    gt_syn_classes = []
    for ao_str, class_id in ao_to_idx.items():
        gt_verb, gt_obj = ao_str.split(" a/an ")
        gt_verb_syn = verb_mapping.get(gt_verb)
        gt_obj_syn  = obj_mapping.get(gt_obj)
        gt_syn_classes.append((gt_verb_syn, gt_obj_syn, class_id))

    lookup = {}
    for pred_verb, pred_obj in pred_verb_obj_pairs:
        pred_verb_syn = verb_mapping.get(pred_verb)
        pred_obj_syn  = obj_mapping.get(pred_obj)

        best_score    = -1.0
        best_class_id = None
        for gt_verb_syn, gt_obj_syn, class_id in gt_syn_classes:
            v_sim = get_similarity(pred_verb_syn, gt_verb_syn, verb_sim)
            o_sim = get_similarity(pred_obj_syn,  gt_obj_syn,  obj_sim)
            sim   = (v_sim + o_sim) / 2.0
            if sim > best_score:
                best_score    = sim
                best_class_id = class_id
        lookup[(pred_verb, pred_obj)] = (best_class_id, best_score)

    return lookup



# Per-image evaluation

def evaluate_image(
    image_id: str,
    gts: list,
    preds: pd.DataFrame,
    ao_to_idx: dict,
    verb_mapping: dict,
    obj_mapping: dict,
    verb_sim: dict,
    obj_sim: dict,
    fp_class_lookup: dict,
    iou_thresh: float,
    fp_thresh: float,
    tp_scores: np.ndarray,
    fp_scores: np.ndarray,
    gt_counts: np.ndarray,
    log,
):
    log.debug(f"\nEvaluating image: {image_id}")
    used_pred_indices = set()

    
    for gt_ao, gt_h, gt_o in gts:
        gt_verb, gt_obj = gt_ao.split(" a/an ")
        gt_verb_syn = verb_mapping.get(gt_verb)
        gt_obj_syn  = obj_mapping.get(gt_obj)
        gt_class_id = ao_to_idx[gt_ao]

        gt_counts[gt_class_id] += 1
        log.debug(f"\n GT: {gt_ao} (class {gt_class_id})")

        best_sim      = -1.0
        best_pred_idx = None
        best_info     = {}

        for idx, pred in preds.iterrows():
            if idx in used_pred_indices:
                continue

            iou = box_iou_min(gt_h, gt_o, pred["human_box"], pred["object_box"])
            if iou < iou_thresh:
                continue

            pred_verb_syns = parse_synsets(pred["verb_synsets"])
            pred_obj_syns  = parse_synsets(pred["object_synsets"])

            v_sim = max_similarity(gt_verb_syn, pred_verb_syns, verb_sim)
            o_sim = max_similarity(gt_obj_syn,  pred_obj_syns,  obj_sim)
            sim   = (v_sim + o_sim) / 2.0

            if sim > best_sim:
                best_sim      = sim
                best_pred_idx = idx
                best_info     = dict(
                    pred_ao=f"{pred['verb']} a/an {pred['object']}",
                    v_sim=v_sim, o_sim=o_sim, iou=iou,
                )

        if best_pred_idx is not None:
            log.debug(f"     Matched: {best_info['pred_ao']}")
            log.debug(
                f"     Similarity: verb={best_info['v_sim']:.3f}, "
                f"obj={best_info['o_sim']:.3f}, total={best_sim:.3f} | IoU={best_info['iou']:.3f}"
            )
            used_pred_indices.add(best_pred_idx)
            tp_scores[gt_class_id] += best_sim
            fp_scores[gt_class_id] += 1.0 - best_sim
        else:
            log.debug("    No matched prediction with IoU >= threshold")

    
    for idx, pred in preds.iterrows():
        if idx in used_pred_indices:
            continue

        pred_verb_syns = parse_synsets(pred["verb_synsets"])
        pred_obj_syns  = parse_synsets(pred["object_synsets"])

        # Use precomputed best class for this pred's surface-form (verb, object)
        p_verb = str(pred["verb"]).strip()
        p_obj  = str(pred["object"]).strip().lower().replace(" ", "_")

        result = fp_class_lookup.get((p_verb, p_obj))

        if result is not None:
            best_class, best_sim = result
            if best_class is not None and best_sim > fp_thresh:
                fp_scores[best_class] += 1.0
                log.debug(
                    f"\nUnmatched pred (idx={idx}): {pred['verb']} a/an {pred['object']} "
                    f"-> class {best_class} | sim={best_sim:.3f}"
                )
            else:
                log.debug(
                    f"\nIgnored unmatched pred (idx={idx}) | sim={best_sim:.3f}"
                )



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
    gt_df = load_ground_truth("annotations/single_pair_hoi.csv")

    all_ao    = sorted(set(gt_df["verb"] + " a/an " + gt_df["object"]))
    ao_to_idx = {ao: i for i, ao in enumerate(all_ao)}
    num_classes = len(ao_to_idx)

    gt_lookup = defaultdict(list)
    for _, row in gt_df.iterrows():
        ao = f"{row['verb']} a/an {row['object']}"
        if ao in ao_to_idx:
            gt_lookup[row["image_filename"]].append((ao, row["human_box"], row["object_box"]))

    tqdm.write("Loading predictions...")
    pred_df = load_predictions(
        args.pred_csv,
        score_thresh=args.score_thresh,
        valid_images=set(gt_lookup.keys()),
    )

    tqdm.write("Precomputing FP class lookup table...")
    unique_verb_obj_pairs = set(
        zip(pred_df["verb"].str.strip(), pred_df["object"].str.strip().str.lower().str.replace(" ", "_"))
    )
    fp_class_lookup = build_fp_class_lookup(
        unique_verb_obj_pairs,
        ao_to_idx, verb_mapping, obj_mapping, verb_sim, obj_sim,
    )

    msg = (
        f"GT images: {len(gt_lookup)} | "
        f"Pred images: {pred_df['image'].nunique()} | "
        f"Classes: {num_classes}"
    )
    tqdm.write(msg)
    log.info(msg)

    tp_scores = np.zeros(num_classes)
    fp_scores = np.zeros(num_classes)
    gt_counts = np.zeros(num_classes)

    pred_by_image = {img: grp for img, grp in pred_df.groupby("image")}

    for image_id, gts in tqdm(gt_lookup.items(), desc="Evaluating", unit="img"):
        preds = pred_by_image.get(image_id)
        if preds is None or preds.empty:
            
            for gt_ao, _, _ in gts:
                gt_counts[ao_to_idx[gt_ao]] += 1
            continue

        evaluate_image(
            image_id, gts, preds,
            ao_to_idx, verb_mapping, obj_mapping, verb_sim, obj_sim,
            fp_class_lookup=fp_class_lookup,
            iou_thresh=args.iou_thresh,
            fp_thresh=args.fp_thresh,
            tp_scores=tp_scores,
            fp_scores=fp_scores,
            gt_counts=gt_counts,
            log=log,
        )

    
    per_class_f1 = []
    for class_id in range(num_classes):
        tp = tp_scores[class_id]
        fp = fp_scores[class_id]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / gt_counts[class_id] if gt_counts[class_id] > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class_f1.append(f1)

    mean_f1 = float(np.mean(per_class_f1))

  
    total_gt    = int(np.sum(gt_counts))
    total_tp    = float(np.sum(tp_scores))
    total_preds = len(pred_df)
    total_fp    = float(np.sum(fp_scores))
    total_fn    = total_gt - total_tp

    summary_lines = [
        f"\nMean F1 across all {num_classes} classes: {mean_f1:.4f}",
        "\nOverall Evaluation Metrics",
        f"  GT Miss Rate   (FN%):         {100 * total_fn / total_gt if total_gt else 0:.2f}%",
        f"  Pred Miss Rate (FP%):         {100 * total_fp / total_preds if total_preds else 0:.2f}%",
        f"  Matching Accuracy (TP/GT):    {100 * total_tp / total_gt if total_gt else 0:.2f}%",
        f"  Prediction Precision (TP/P):  {100 * total_tp / total_preds if total_preds else 0:.2f}%",
        f"\nLog saved to: {args.output_log}",
        f"mF1: {mean_f1:.4f}",
    ]

    for line in summary_lines:
        tqdm.write(line)
        log.info(line)


if __name__ == "__main__":
    main()
