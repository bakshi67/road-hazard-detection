"""
Grad-CAM based explainability (XAI) for the YOLOv8 road hazard detector.

Highlights which regions of an input image most influenced the model's
detection of a chosen class, by hooking into the last Conv2d layer of the
YOLOv8 backbone and backpropagating from a target class score.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def preprocess_image_for_model(image_path, img_size=640, model_device=None):
    """Load an image and prepare a gradient-enabled input tensor for Grad-CAM."""
    img_original = cv2.imread(image_path)
    img_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)

    img_resized = cv2.resize(img_original, (img_size, img_size))
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0)

    if model_device:
        img_tensor = img_tensor.to(model_device)

    img_tensor.requires_grad_(True)
    return img_original, img_tensor


class GradCAM:
    """Grad-CAM wrapper around a trained Ultralytics YOLO model."""

    def __init__(self, model):
        self.model = model
        self._feature_maps = None
        self._gradients = None
        self._hook_handles = []
        self._original_inplace_states = {}

        self.device = next(self.model.model.parameters()).device
        self.model.model.to(self.device)

        for param in self.model.model.parameters():
            param.requires_grad = True

        self._find_target_layer()

    def _find_target_layer(self):
        """Locate the last Conv2d layer in the model's backbone and register hooks."""
        backbone = self.model.model.model[0]

        target_layer = None
        for _, module in backbone.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                target_layer = module

        if target_layer is None:
            raise ValueError("Could not find a target Conv2d layer in the model's backbone.")

        self.target_layer = target_layer
        self._register_hooks(self.target_layer)

    def _register_hooks(self, layer):
        def forward_hook(module, input, output):
            self._feature_maps = output

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0]

        self._remove_hooks()
        h1 = layer.register_forward_hook(forward_hook)
        h2 = layer.register_full_backward_hook(backward_hook)
        self._hook_handles = [h1, h2]

    def _remove_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles = []

    def _set_inplace_silu(self, inplace=False):
        """Temporarily disable in-place SiLU activations (required for Grad-CAM backprop)."""
        for module in self.model.model.modules():
            if isinstance(module, nn.SiLU):
                if inplace:
                    if module in self._original_inplace_states:
                        module.inplace = self._original_inplace_states[module]
                else:
                    if module not in self._original_inplace_states:
                        self._original_inplace_states[module] = module.inplace
                    module.inplace = False

    def __call__(self, img_tensor, target_bbox_idx, target_class_idx, image_size):
        self._feature_maps = None
        self._gradients = None
        self.model.zero_grad()

        original_train_state = self.model.model.training
        self.model.model.train()
        self._set_inplace_silu(inplace=False)

        try:
            with torch.enable_grad():
                raw_output = self.model.model(img_tensor)

            self.model.model.train(original_train_state)

            target_score = self._extract_target_score(raw_output, target_bbox_idx, target_class_idx)
            if target_score is None:
                raise ValueError("Could not extract target score from raw model output for Grad-CAM.")

            if not target_score.requires_grad or target_score.grad_fn is None:
                print("Error: computation graph broken before target score; Grad-CAM cannot proceed.")
                return None, None

            target_score.backward(retain_graph=True)

            if self._gradients is None or self._feature_maps is None:
                print("Hooks did not capture gradients/features.")
                return None, None

            gradients = self._gradients.detach().cpu().numpy()
            feature_maps = self._feature_maps.detach().cpu().numpy()

            pooled_grads = np.mean(gradients, axis=(2, 3))[0, :]
            weighted_activations = feature_maps[0] * pooled_grads[:, None, None]
            heatmap = np.sum(weighted_activations, axis=0)
            heatmap = np.maximum(heatmap, 0)

            if np.max(heatmap) > 0:
                heatmap = heatmap / np.max(heatmap)
            else:
                print("Heatmap is all zeros after ReLU and normalization.")
                return None, None

            heatmap = cv2.resize(heatmap, image_size)

            with torch.no_grad():
                results_for_bbox = self.model(img_tensor.detach(), verbose=False)
            boxes = results_for_bbox[0].boxes

            if len(boxes) == 0:
                print("No boxes detected in no_grad inference for bbox extraction.")
                return None, None

            if target_bbox_idx >= len(boxes):
                target_bbox_idx = 0

            bbox = boxes[target_bbox_idx].xyxy[0].cpu().numpy()
            return heatmap, bbox

        except Exception as e:
            print(f"GradCAM error: {e}")
            raise
        finally:
            self._remove_hooks()
            self._set_inplace_silu(inplace=True)

    def _extract_target_score(self, raw_output, target_bbox_idx, target_class_idx):
        """Pull out the scalar class score to backpropagate from, handling the
        several raw output shapes Ultralytics may return."""
        if isinstance(raw_output, dict):
            if "scores" in raw_output:
                raw_scores_all_proposals = raw_output["scores"][0]
                if raw_scores_all_proposals.dim() == 2 and raw_scores_all_proposals.shape[1] == self.model.model.nc:
                    class_scores = raw_scores_all_proposals[:, target_class_idx]
                elif raw_scores_all_proposals.dim() == 2 and raw_scores_all_proposals.shape[0] == self.model.model.nc:
                    class_scores = raw_scores_all_proposals[target_class_idx, :]
                else:
                    raise ValueError(f"Unexpected 'scores' tensor shape: {raw_scores_all_proposals.shape}")

                if target_bbox_idx >= class_scores.shape[0]:
                    target_bbox_idx = torch.argmax(class_scores).item() if class_scores.numel() > 0 else 0
                return class_scores[target_bbox_idx]

            if "pred" in raw_output:
                pred_tensor = raw_output["pred"]
                if isinstance(pred_tensor, (tuple, list)) and pred_tensor:
                    pred_tensor = pred_tensor[0]
                class_scores = pred_tensor[0, 5 + target_class_idx, :]
                if target_bbox_idx >= class_scores.shape[0]:
                    target_bbox_idx = 0
                return class_scores[target_bbox_idx]

            raise ValueError(f"Raw output dict missing 'pred'/'scores' keys: {raw_output.keys()}")

        if isinstance(raw_output, (tuple, list)):
            pred_tensor = raw_output[0]
            if isinstance(pred_tensor, (tuple, list)) and pred_tensor:
                pred_tensor = pred_tensor[0]
            class_scores = pred_tensor[0, 5 + target_class_idx, :]
            if target_bbox_idx >= class_scores.shape[0]:
                target_bbox_idx = 0
            return class_scores[target_bbox_idx]

        if isinstance(raw_output, torch.Tensor):
            class_scores = raw_output[0, 5 + target_class_idx, :]
            if target_bbox_idx >= class_scores.shape[0]:
                target_bbox_idx = 0
            return class_scores[target_bbox_idx]

        raise TypeError(f"Unexpected raw model output format: {type(raw_output)}")


def visualize_gradcam(image_path, model, grad_cam=None, target_class=1, img_size=640):
    """Run Grad-CAM on an image for a chosen target class and plot the heatmap overlay."""
    if grad_cam is None:
        grad_cam = GradCAM(model)

    model_device = next(grad_cam.model.model.parameters()).device
    img_original, img_tensor = preprocess_image_for_model(image_path, img_size=img_size, model_device=model_device)

    results = model(img_tensor.detach(), verbose=False)
    detections = results[0].boxes

    if len(detections) == 0:
        print("No hazards detected in this image to apply Grad-CAM.")
        return None

    target_idx, max_conf = None, -1
    for i, det in enumerate(detections):
        if int(det.cls.item()) == target_class and det.conf.item() > max_conf:
            max_conf = det.conf.item()
            target_idx = i

    if target_idx is None:
        target_idx = 0
        target_class = int(detections[target_idx].cls.item())

    heatmap, bbox = grad_cam(
        img_tensor, target_bbox_idx=target_idx, target_class_idx=target_class,
        image_size=(img_original.shape[1], img_original.shape[0]),
    )

    if heatmap is None:
        print("Failed to generate Grad-CAM heatmap.")
        return None

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    superimposed = cv2.addWeighted(img_original, 0.5, heatmap_colored, 0.5, 0)

    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(superimposed, (x1, y1), (x2, y2), (0, 255, 0), 2)

    plt.figure(figsize=(12, 10))
    plt.imshow(superimposed)
    plt.title(f"Grad-CAM for Class {target_class} detection (Conf: {detections[target_idx].conf.item():.2f})")
    plt.axis("off")
    plt.show()
    return superimposed
