import cv2
import numpy as np
import os


def read_image(path: str) -> np.ndarray:
    """Reads an image from the given path. Supports jpg, jpeg, png."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input file {path} not found.")
    ext = os.path.splitext(path)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png"]:
        raise ValueError(
            "Unsupported image type! Please use .jpg, .jpeg, or .png files.")
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Failed to read image {path}.")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Converts a BGR image to grayscale."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def find_candidate_regions(gray: np.ndarray) -> list:
    """Finds contours that could correspond to license plates."""
    edges = cv2.Canny(gray, 100, 200)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def filter_by_aspect_and_shape(contours, min_ar=2.0, max_ar=5.0, min_area=800, eps=0.02):
    """Filters contours to those matching license plate aspect/size/rectangularity."""
    boxes = []
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(approx) == 4:  # rectangular
            x, y, w, h = cv2.boundingRect(approx)
            ar = w / float(h)
            area = w * h
            if min_ar <= ar <= max_ar and area > min_area:
                boxes.append((x, y, w, h))
    return boxes


def draw_boxes(img: np.ndarray, boxes: list, color=(0, 255, 0), thickness=2) -> np.ndarray:
    """Draws rectangles for the given box specs."""
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    return out


def main():
    # Accept .jpg, .jpeg, .png input
    candidates = [f for f in os.listdir(
        '.') if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if len(candidates) == 0:
        raise FileNotFoundError(
            "No suitable image file found (.jpg/.jpeg/.png)")
    in_path = candidates[0]  # take the first suitable image
    out_path = "output.jpg"
    print(f"Processing {in_path} -> {out_path}")
    img = read_image(in_path)
    gray = to_grayscale(img)
    contours = find_candidate_regions(gray)
    boxes = filter_by_aspect_and_shape(contours)
    out_img = draw_boxes(img, boxes)
    cv2.imwrite(out_path, out_img)
    print(f"Saved result to {out_path}")


if __name__ == "__main__":
    main()
