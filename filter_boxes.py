from typing import List, Tuple


def iou(box1, box2):
    """
    Compute Intersection over Union (IoU) between two boxes.
    Boxes format: (x1, y1, x2, y2)
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter_area
    return inter_area / union if union != 0 else 0


def filter_detections(
    boxes: List[Tuple[int, int, int, int]],
    confidences: List[float]
) -> List[int]:
    """
    Filters bounding boxes:
      1. Exclude boxes with width > 3*height or area < 400 px.
      2. For pairs with IoU > 0.4, keep only the highest confidence box.
    Returns indices of valid boxes.
    """
    filtered = []
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        if w > 3 * h:
            continue
        area = w * h
        if area < 400:
            continue
        filtered.append(idx)

    filtered = sorted(filtered, key=lambda i: confidences[i], reverse=True)
    keep = []
    removed = set()
    for i in filtered:
        if i in removed:
            continue
        keep.append(i)
        for j in filtered:
            if i == j or j in removed:
                continue
            if iou(boxes[i], boxes[j]) > 0.4:
                removed.add(j)
    return sorted(keep)
