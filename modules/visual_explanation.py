import cv2
import numpy as np

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


class GradCAMGenerator:
    """
    Generates Grad-CAM heatmaps using the YOLOv8 backbone's last Conv2d layer.
    Falls back to detection-box overlay if torch hooks fail.
    """

    def __init__(self, yolo_model):
        self.yolo_model = yolo_model
        self.activations = None
        self.gradients = None
        self._hooks = []
        self._ready = False

        if not _TORCH_AVAILABLE:
            return

        try:
            target = self._find_target_layer()
            if target is not None:
                h1 = target.register_forward_hook(self._fwd_hook)
                h2 = target.register_full_backward_hook(self._bwd_hook)
                self._hooks = [h1, h2]
                self._ready = True
        except Exception:
            pass

    def _find_target_layer(self):
        nn_model = self.yolo_model.model  # ultralytics YOLO → torch nn.Module
        last_conv = None
        for module in nn_model.modules():
            if isinstance(module, torch.nn.Conv2d):
                last_conv = module
        return last_conv

    def _fwd_hook(self, module, inp, out):
        self.activations = out

    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self, frame):
        """Return (heatmap_bgr, success). heatmap_bgr is same size as frame."""
        if self._ready and _TORCH_AVAILABLE:
            try:
                return self._gradcam_heatmap(frame), True
            except Exception:
                pass
        return self._fallback_heatmap(frame), False

    def _gradcam_heatmap(self, frame):
        import torch

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = (
            torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        )

        self.yolo_model.model.zero_grad()
        with torch.enable_grad():
            tensor.requires_grad_(True)
            preds = self.yolo_model.model(tensor)
            # preds[0]: [1, num_anchors, 4+num_classes] in YOLOv8
            raw = preds[0] if isinstance(preds, (list, tuple)) else preds
            score = raw[..., 4:].max()
            score.backward()

        if self.gradients is None or self.activations is None:
            return self._fallback_heatmap(frame)

        # Pool gradients across channels
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * self.activations).sum(dim=1).squeeze(0)  # [H', W']
        cam = torch.relu(cam).cpu().numpy()

        if cam.max() > 0:
            cam = cam / cam.max()

        cam_resized = cv2.resize(cam, (w, h))
        heatmap = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(frame, 0.55, heatmap, 0.45, 0)
        return overlay

    def _fallback_heatmap(self, frame):
        """
        Optical-flow tabanlı motion heatmap.
        Grad-CAM hook'ları başarısız olduğunda gerçek hareket ısı haritası gösterir.
        Frame'de EN ÇOK hareket eden bölgeler kırmızı renkte vurgulanır.
        """
        try:
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)

            if not hasattr(self, '_prev_gray_fb') or self._prev_gray_fb is None:
                self._prev_gray_fb = blurred
                return frame

            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray_fb, blurred, None,
                pyr_scale=0.5, levels=2, winsize=11,
                iterations=2, poly_n=5, poly_sigma=1.1, flags=0
            )
            self._prev_gray_fb = blurred

            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            mag_full = cv2.resize(mag_norm, (w, h))

            heatmap = cv2.applyColorMap(mag_full, cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(frame, 0.60, heatmap, 0.40, 0)

            cv2.putText(overlay, "Motion Heatmap", (10, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            return overlay
        except Exception:
            return frame


class VisualExplainer:
    def __init__(self):
        self.colors = {
            "object": (0, 0, 255),
            "pose": (255, 0, 255),
            "action": (0, 165, 255),
            "emotion": (255, 255, 0),
            "proximity": (255, 0, 0),
        }
        self._gradcam: GradCAMGenerator | None = None

    def attach_model(self, yolo_model):
        """Call once after ObjectDetector is created to enable Grad-CAM."""
        self._gradcam = GradCAMGenerator(yolo_model)

    def draw_gradcam(self, frame, score_result):
        """Overlay Grad-CAM heatmap when risk is MEDIUM or HIGH."""
        if self._gradcam is None:
            return frame
        level = score_result.get("level", "SAFE")
        if level not in ("MEDIUM", "HIGH"):
            return frame
        overlay, _ = self._gradcam.generate(frame)
        return overlay

    def draw_breakdown(self, frame, score_result):
        breakdown = score_result.get("breakdown", {})
        if not breakdown:
            return frame

        h, w = frame.shape[:2]
        panel_x = max(10, w - 310)
        panel_y = 90
        panel_w = 300
        row_h = 24
        panel_h = 35 + row_h * len(breakdown)

        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            (0, 0, 0),
            -1,
        )
        frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

        cv2.putText(
            frame,
            "Risk contribution",
            (panel_x + 10, panel_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

        for index, (name, value) in enumerate(breakdown.items()):
            y = panel_y + 45 + index * row_h
            color = self.colors.get(name, (255, 255, 255))
            bar_width = int(min(value / 0.35, 1.0) * 130)
            cv2.putText(
                frame,
                f"{name}: {value:.3f}",
                (panel_x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )
            cv2.rectangle(frame, (panel_x + 145, y - 12), (panel_x + 275, y - 4), (60, 60, 60), -1)
            cv2.rectangle(frame, (panel_x + 145, y - 12), (panel_x + 145 + bar_width, y - 4), color, -1)

        return frame
