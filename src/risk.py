"""
Hazard risk prediction, prioritization, and Road Risk Index calculation.

Builds on top of the severity scores computed in ``severity.py`` to provide:
  * per-hazard risk scores
  * ranking / prioritization of hazards within a frame
  * an aggregated, categorized "Road Risk Index" for the whole frame
"""

import cv2
import matplotlib.pyplot as plt

from .severity import CLASS_SEVERITY_MAPPING


def calculate_hazard_risk(detection_results, img_width, img_height, class_severity_map=CLASS_SEVERITY_MAPPING):
    """
    Calculate a risk score for every hazard detected in an image.

    Currently risk reuses the severity formula (base_class_risk * bbox_area_ratio * confidence)
    but is kept as a separate function so risk modeling can evolve independently
    of severity modeling (e.g. incorporating hazard type likelihood of impact).
    """
    all_hazard_risks = []
    image_area = img_width * img_height

    for r in detection_results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            class_id = int(box.cls.item())
            confidence = box.conf.item()
            _, _, bbox_w, bbox_h = box.xywh[0].cpu().numpy()

            bbox_area = bbox_w * bbox_h
            bbox_area_ratio = bbox_area / image_area

            base_risk = class_severity_map.get(class_id, 1.0)
            risk_score = base_risk * bbox_area_ratio * confidence

            all_hazard_risks.append({
                "class_id": class_id,
                "confidence": confidence,
                "bbox_area_ratio": bbox_area_ratio,
                "risk_score": risk_score,
                "bbox_coords": box.xyxy[0].cpu().numpy(),
            })
    return all_hazard_risks


def prioritize_hazards(hazard_risks, high_priority_threshold=0.1):
    """
    Rank detected hazards by risk score and flag any that exceed a
    high-priority threshold.

    Returns:
        tuple: (sorted_hazards, has_high_priority_hazards)
    """
    if not hazard_risks:
        return [], False

    sorted_hazards = sorted(hazard_risks, key=lambda x: x["risk_score"], reverse=True)
    has_high_priority_hazards = any(h["risk_score"] >= high_priority_threshold for h in sorted_hazards)

    return sorted_hazards, has_high_priority_hazards


def calculate_road_risk_index(hazard_risks, low_threshold=0.05, medium_threshold=0.15):
    """
    Aggregate individual hazard risk scores into a single, categorized
    Road Risk Index for the frame.

    Returns:
        tuple: (overall_image_risk, risk_category) where risk_category is
        one of 'Low', 'Medium', 'High'.
    """
    overall_image_risk = sum(h["risk_score"] for h in hazard_risks)

    if overall_image_risk < low_threshold:
        risk_category = "Low"
    elif overall_image_risk < medium_threshold:
        risk_category = "Medium"
    else:
        risk_category = "High"

    return overall_image_risk, risk_category


def visualize_prioritized_hazards(image_path, model, high_priority_threshold=0.05,
                                   class_severity_map=CLASS_SEVERITY_MAPPING):
    """Run inference, compute risk, prioritize hazards, and plot the result."""
    results = model(image_path)

    img_original = cv2.imread(image_path)
    img_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)
    h_orig, w_orig, _ = img_original.shape

    hazard_risks = calculate_hazard_risk(results, w_orig, h_orig, class_severity_map)
    prioritized_hazards, has_high_priority = prioritize_hazards(hazard_risks, high_priority_threshold)

    plt.figure(figsize=(12, 10))
    plt.imshow(img_original)
    ax = plt.gca()

    if prioritized_hazards:
        for ph in prioritized_hazards:
            risk = ph["risk_score"]
            x1, y1, x2, y2 = ph["bbox_coords"]
            is_high = risk >= high_priority_threshold
            edge_color = "red" if is_high else "orange"

            rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=edge_color, linewidth=2)
            ax.add_patch(rect)
            label = f"Class {ph['class_id']} (Conf: {ph['confidence']:.2f}, Risk: {risk:.2f})"
            label += " (HIGH PRIORITY)" if is_high else ""
            ax.text(x1, y1 - 10, label, color="white" if is_high else "black",
                    backgroundcolor=edge_color, fontsize=8)

        title = "Hazard Prioritization (HIGH PRIORITY HAZARDS DETECTED!)" if has_high_priority \
            else "Hazard Prioritization (No High Priority Hazards)"
        plt.title(title)
    else:
        plt.title("No hazards detected.")

    plt.axis("off")
    plt.show()
    return prioritized_hazards, has_high_priority


def visualize_road_risk_index(image_path, model, low_threshold=0.05, medium_threshold=0.15,
                               class_severity_map=CLASS_SEVERITY_MAPPING):
    """Run inference and plot the aggregated Road Risk Index for the frame."""
    results = model(image_path)

    img_original = cv2.imread(image_path)
    img_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)
    h_orig, w_orig, _ = img_original.shape

    hazard_risks = calculate_hazard_risk(results, w_orig, h_orig, class_severity_map)
    overall_index, category = calculate_road_risk_index(hazard_risks, low_threshold, medium_threshold)

    plt.figure(figsize=(12, 10))
    plt.imshow(img_original)
    ax = plt.gca()

    for hr in hazard_risks:
        x1, y1, x2, y2 = hr["bbox_coords"]
        rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="green", linewidth=2)
        ax.add_patch(rect)
        label = f"Class {hr['class_id']} (Conf: {hr['confidence']:.2f}, Risk: {hr['risk_score']:.2f})"
        ax.text(x1, y1 - 10, label, color="white", backgroundcolor="green", fontsize=8)

    plt.title(f"Road Risk Index: {overall_index:.2f} ({category})")
    plt.axis("off")
    plt.show()
    return overall_index, category
