"""
Hazard severity estimation for the Road Hazard Detection system.

Given YOLOv8 detection results, this module computes a severity score for
each detected hazard based on its class, its bounding-box area relative to
the frame, and the model's detection confidence.
"""

import cv2
import matplotlib.pyplot as plt

# Base severity assigned to each class. Adjust based on domain knowledge.
# 0 -> minor hazard (e.g. small crack/pothole), 1 -> major hazard (e.g. large debris/severe damage)
CLASS_SEVERITY_MAPPING = {
    0: 1.0,
    1: 2.5,
}


def calculate_hazard_severity(detection_results, img_width, img_height, class_severity_map):
    """
    Calculate a severity score for every hazard detected in an image.

    Args:
        detection_results: Results object returned by a YOLO model call, e.g. ``model(image_path)``.
        img_width (int): Width of the original image in pixels.
        img_height (int): Height of the original image in pixels.
        class_severity_map (dict): Mapping of class_id -> base severity score.

    Returns:
        list[dict]: One entry per detection with keys ``class_id``, ``confidence``,
        ``bbox_area_ratio``, ``severity_score`` and ``bbox_coords``.
    """
    all_hazard_scores = []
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

            base_severity = class_severity_map.get(class_id, 1.0)
            severity_score = base_severity * bbox_area_ratio * confidence

            all_hazard_scores.append({
                "class_id": class_id,
                "confidence": confidence,
                "bbox_area_ratio": bbox_area_ratio,
                "severity_score": severity_score,
                "bbox_coords": box.xyxy[0].cpu().numpy(),
            })
    return all_hazard_scores


def visualize_severity(image_path, model, class_severity_map=CLASS_SEVERITY_MAPPING):
    """Run inference on ``image_path`` and plot detections annotated with severity scores."""
    results = model(image_path)

    img_original = cv2.imread(image_path)
    img_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)
    h_orig, w_orig, _ = img_original.shape

    hazard_scores = calculate_hazard_severity(results, w_orig, h_orig, class_severity_map)

    plt.figure(figsize=(12, 10))
    plt.imshow(img_original)
    ax = plt.gca()

    overall_image_severity = 0.0
    if hazard_scores:
        for hs in hazard_scores:
            overall_image_severity += hs["severity_score"]
            x1, y1, x2, y2 = hs["bbox_coords"]
            rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="cyan", linewidth=2)
            ax.add_patch(rect)
            label_text = f"Class {hs['class_id']} (Conf: {hs['confidence']:.2f}, Sev: {hs['severity_score']:.2f})"
            ax.text(x1, y1 - 10, label_text, color="white", backgroundcolor="blue", fontsize=8)
        plt.title(f"Inference with Severity Estimation (Total Image Severity: {overall_image_severity:.2f})")
    else:
        plt.title("No hazards detected.")

    plt.axis("off")
    plt.show()
    return hazard_scores
