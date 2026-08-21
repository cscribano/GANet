
import torch
from torchmetrics import Metric
from scipy.optimize import linear_sum_assignment

import cv2
import numpy as np
from typing import Optional, Tuple
DEBUG = False

class LaneF1Metric(Metric):
    higher_is_better = True
    full_state_update = False

    def __init__(
            self,
            thresholds_px=(5.0, 10.0, 20.0),
            thresholds_iou=(0.5, 0.75),
            min_common: int = 5,
            matching: str = "mask",
            image_size: Optional[Tuple[int, int]] = None,
            **kwargs,
    ):
        super().__init__(**kwargs)

        self.matching = matching
        assert matching in ["polyline", "mask"]
        if matching == "mask":
            assert image_size is not None
            self.image_width, self.image_height = image_size
        else:
            self.image_width, self.image_height = None, None

        thresholds = thresholds_iou if self.matching == "mask" else thresholds_px
        self.thresholds = tuple(float(t) for t in thresholds)
        self.min_common = min_common

        T = len(self.thresholds)

        self.add_state("tp", default=torch.zeros(T, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("fp", default=torch.zeros(T, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("fn", default=torch.zeros(T, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("sum_error", default=torch.zeros(T, dtype=torch.float), dist_reduce_fx="sum")
        self.add_state("num_matches", default=torch.zeros(T, dtype=torch.long), dist_reduce_fx="sum")

    @staticmethod
    def _order_polyline_points(points):
        """
        Orders unordered points along their dominant geometric direction.
        Works for vertical, horizontal, and diagonal markings.
        """
        pts = points.float()

        if pts.shape[0] <= 2:
            return pts

        center = pts.mean(dim=0, keepdim=True)
        centered = pts - center

        # Principal direction
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        direction = vh[0]  # shape (2,)

        # Project points onto principal axis
        t = centered @ direction

        order = torch.argsort(t)
        return pts[order]

    @staticmethod
    def _resample_polyline_by_arclength(points, num_samples=50):
        """
        points: Tensor (K, 2), ordered polyline

        returns:
            Tensor (num_samples, 2)
        """
        pts = points.float()

        if pts.shape[0] < 2:
            return pts

        diffs = pts[1:] - pts[:-1]
        seg_lengths = torch.linalg.norm(diffs, dim=1)

        cumulative = torch.cat([
            torch.zeros(1, device=pts.device, dtype=pts.dtype),
            torch.cumsum(seg_lengths, dim=0),
        ])

        total_length = cumulative[-1]

        if total_length < 1e-6:
            return pts[:1].repeat(num_samples, 1)

        target = torch.linspace(
            0,
            total_length,
            num_samples,
            device=pts.device,
            dtype=pts.dtype,
        )

        idx = torch.searchsorted(cumulative, target, right=False)
        idx = idx.clamp(1, len(cumulative) - 1)

        t0 = cumulative[idx - 1]
        t1 = cumulative[idx]

        p0 = pts[idx - 1]
        p1 = pts[idx]

        alpha = (target - t0) / (t1 - t0).clamp_min(1e-6)
        alpha = alpha.unsqueeze(1)

        return p0 + alpha * (p1 - p0)

    @staticmethod
    def _polyline_distance(pred, gt, num_samples=50, mode="mean"):
        """
        Orientation-agnostic distance between two polylines.

        Handles reversed point order by checking both directions.
        """
        pred_ordered = LaneF1Metric._order_polyline_points(pred)
        gt_ordered = LaneF1Metric._order_polyline_points(gt)

        p = LaneF1Metric._resample_polyline_by_arclength(pred_ordered, num_samples)
        g = LaneF1Metric._resample_polyline_by_arclength(gt_ordered, num_samples)

        d_forward = torch.linalg.norm(p - g, dim=1).mean()
        d_reverse = torch.linalg.norm(torch.flip(p, dims=[0]) - g, dim=1).mean()

        if mode == "mean":
            return torch.minimum(d_forward, d_reverse)

        elif mode == "max":
            d_forward = torch.linalg.norm(p - g, dim=1).max()
            d_reverse = torch.linalg.norm(torch.flip(p, dims=[0]) - g, dim=1).max()
            return torch.minimum(d_forward, d_reverse)

        elif mode == "p90":
            d_forward = torch.quantile(torch.linalg.norm(p - g, dim=1), 0.9)
            d_reverse = torch.quantile(torch.linalg.norm(torch.flip(p, dims=[0]) - g, dim=1), 0.9)
            return torch.minimum(d_forward, d_reverse)

        else:
            raise ValueError(f"Unknown mode: {mode}")

    @staticmethod
    def polyline_to_mask(points, image_shape, thickness=5):
        """
        points:      tensor (K, 2), xy coordinates
        image_shape: (H, W)
        thickness:   polyline thickness in pixels

        returns uint8 mask with values {0, 1}
        """
        H, W = image_shape
        device = points.device

        points = LaneF1Metric._order_polyline_points(points)
        points = LaneF1Metric._resample_polyline_by_arclength(points, 50)

        pts = points.to(torch.float32)
        pts[:, 0] = torch.clip(pts[:, 0], 0, W - 1)
        pts[:, 1] = torch.clip(pts[:, 1], 0, H - 1)

        pts = torch.round(pts).to(torch.int32)

        mask = np.zeros((H, W), dtype=np.uint8)

        if len(pts) >= 2:
            pts = pts.cpu().numpy()
            cv2.polylines(
                mask,
                [pts.reshape(-1, 1, 2)],
                isClosed=False,
                color=1,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )

            mask = (mask > 0).astype(np.uint8)

        mask = torch.from_numpy(mask).to(device)

        return mask

    @staticmethod
    def _iou_distance(pred_mask, gt_mask, eps=1e-6):
        
        pred_mask = pred_mask.to(torch.bool)
        gt_mask = gt_mask.to(torch.bool)

        inter = torch.logical_and(pred_mask, gt_mask).sum()
        union = torch.logical_or(pred_mask, gt_mask).sum()

        return -1 * (inter / (union + eps))

    def _match_once(self, pred_lanes,
                    gt_lanes,
                    threshold=10.0,
                    num_samples=50,
                    distance_mode="mean"):

        n_pred = len(pred_lanes)
        n_gt = len(gt_lanes)

        if n_pred == 0:
            return 0, 0, n_gt, 0.0, 0

        if n_gt == 0:
            return 0, n_pred, 0, 0.0, 0

        device = pred_lanes[0]["points"].device

        cost = torch.full(
            (n_pred, n_gt),
            float("inf"),
            device=device,
            dtype=torch.float32,
        )

        if self.matching == "polyline":
            for i, pred in enumerate(pred_lanes):
                for j, gt in enumerate(gt_lanes):
                    if pred["class"] != gt["class"]:
                        continue

                    cost[i, j] = self._polyline_distance(
                        pred["points"],
                        gt["points"].to(device),
                        num_samples=num_samples,
                        mode=distance_mode,
                    )

        elif self.matching == "mask":
            thickness_px = max(3, round(0.003 * self.image_width))
            assert threshold > 0 and threshold < 1, "IoU thresholds should be in [0, 1]"
            pred_masks = [
                self.polyline_to_mask(p["points"], (self.image_height, self.image_width), thickness=thickness_px)
                for p in pred_lanes
            ]

            gt_masks = [
                self.polyline_to_mask(g["points"].to(device), (self.image_height, self.image_width), thickness=thickness_px)
                for g in gt_lanes
            ]

            debug_pred = torch.stack(pred_masks, dim=0).max(dim=0)[0] * 255
            debug_gt = torch.stack(gt_masks, dim=0).max(dim=0)[0] * 255

            cv2.imwrite("p_mask.png", debug_pred.cpu().numpy())
            cv2.imwrite("g_mask.png", debug_gt.cpu().numpy())

            # while cv2.waitKey(1) != ord('q'):
            #     pass
            count_err = 0
            count_g = 0
            # print(pred_lanes[0])
            for i, pred in enumerate(pred_lanes):
                for j, gt in enumerate(gt_lanes):
                    if pred["class"] != gt["class"]:
                        # print(pred['class'])
                        # print(gt["class"])
                        count_err += 1 
                        continue
                    count_g +=1

                    pred_mask = pred_masks[i]
                    gt_mask = gt_masks[j]
                    cost[i, j] = self._iou_distance(pred_mask, gt_mask)
            # print("count err:", count_err, "count giusto", count_g)
        else:
            raise ValueError

        cost_np = cost.detach().cpu().numpy()
        cost_np[~torch.isfinite(cost).detach().cpu().numpy()] = 1e9

        # hungarian matching
        rows, cols = linear_sum_assignment(cost_np)
        candidate_pairs = list(zip(rows, cols))

        matches = []

        for i, j in candidate_pairs:
            d = cost[i, j]
            if self.matching == "mask":
                d = -d
                cond = d >= threshold
            else:
                cond = d <= threshold

            if torch.isfinite(d) and cond:
                # print(f" {pred_lanes[i]} -- {gt_lanes[j]}, {cost[i, j]}")
                matches.append((i, j, float(d.item())))

        tp = len(matches)
        num_matches = tp
        fp = n_pred - tp
        fn = n_gt - tp

        matched_distances = float(sum([m[2] for m in matches]))

        return tp, fp, fn, matched_distances, num_matches


    def update(self, preds, targets):
        for pred_lanes, gt_lanes in zip(preds, targets):
            for k, thr in enumerate(self.thresholds):

                #---------- debug
                if DEBUG:
                    ps = []
                    gs = []
                    for pred in pred_lanes:
                        pred_ordered = LaneF1Metric._order_polyline_points(pred["points"])
                        p = LaneF1Metric._resample_polyline_by_arclength(pred_ordered, 50)
                        ps.append(p.cpu().numpy())

                    for gt in gt_lanes:
                        gt_ordered = LaneF1Metric._order_polyline_points(gt["points"])
                        g = LaneF1Metric._resample_polyline_by_arclength(gt_ordered, 50)
                        gs.append(g.cpu().numpy())

                    # debug
                    p_mask = lanes_to_mask(ps, 320, 640)
                    g_mask = lanes_to_mask(gs, 320, 640)

                    cv2.imwrite("p_mask.png", p_mask)
                    cv2.imwrite("g_mask.png", g_mask)

                    # while cv2.waitKey(1) != ord('q'):
                    #     pass
                #------------"""

                tp, fp, fn, err, nm = self._match_once(pred_lanes, gt_lanes, thr)

                self.tp[k] += tp
                self.fp[k] += fp
                self.fn[k] += fn
                self.sum_error[k] += err
                self.num_matches[k] += nm

    def compute(self):
        tp = self.tp.float()
        fp = self.fp.float()
        fn = self.fn.float()

        print(f"TP: {tp}, FP: {fp}, FN: {fn}")

        precision = tp / (tp + fp).clamp_min(1)
        recall = tp / (tp + fn).clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)

        mean_error = self.sum_error / self.num_matches.float().clamp_min(1)
        mean_error = torch.where(
            self.num_matches > 0,
            mean_error,
            torch.full_like(mean_error, float("nan")),
            )

        err_key = "iou" if self.matching == "mask" else "error"
        results = {}
        for i, t in enumerate(self.thresholds):
            # Formatta il nome della soglia (es. 5.0 diventa 5)
            t_label = int(t) if t.is_integer() else t
            
            # Popola il dizionario
            results[f"precision_{t_label}"] = precision[i]
            results[f"recall_{t_label}"] = recall[i]
            results[f"f1_{t_label}"] = f1[i]
            results[f"mean_{err_key}_{t_label}"] = mean_error[i]
            
        return results


def lanes_to_mask(lanes, h, w):
    gt_mask = np.zeros((h, w), dtype=np.uint8)
    for points in lanes:
        points = points.astype(np.int32)

        # Draw mask
        points = points.reshape((-1, 1, 2))
        gt_mask = cv2.polylines(gt_mask, [points], False, (255,255,255), 2)

    return gt_mask

