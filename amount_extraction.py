from PIL import Image
import cv2
import numpy as np
import os

# ✅ Import the final line-removal logic
from final_preprocess import final_crop_left_portion


def crop_right_middle(image_path, output_path, height_start_ratio=0.30, height_end_ratio=0.70, width_start_ratio=0.60):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"❌ File not found: {image_path}")

    image = Image.open(image_path)
    cv_image = np.array(image.convert("RGB"))
    height, width, _ = cv_image.shape

    top = int(height_start_ratio * height)
    bottom = int(height_end_ratio * height) - 80
    left = int(width_start_ratio * width) + 100
    right = width - 20

    right_middle_crop = cv_image[top:bottom, left:right]
    cv2.imwrite(output_path, right_middle_crop)
    print(f"🖼️ Right-middle crop saved to: {output_path}")
    return output_path


def extract_largest_rectangle(image_path, output_path):
    image = Image.open(image_path)
    cv_image = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"[DEBUG] Found {len(contours)} contours")

    max_area = 0
    largest_cnt = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > max_area:
            max_area = area
            largest_cnt = cnt

    if largest_cnt is not None:
        x, y, w, h = cv2.boundingRect(largest_cnt)
        largest_crop = cv_image[y:y + h, x:x + w]
        cv2.imwrite(output_path, largest_crop)
        print(f"🖼️ Largest rectangle crop saved to: {output_path}")
        return output_path
    else:
        print("⚠️ No large rectangular region found.")
        return None


def clean_amount_region_pipeline(input_image_path: str) -> str:
    """
    Full pipeline: crop right-middle of cheque, extract largest box, remove left portion and lines.

    Args:
        input_image_path (str): Path to the full cheque image.

    Returns:
        str: Path to final cleaned image.
    """
    intermediate_crop = "right_middle.jpg"
    largest_box_path = "largest_box.jpg"
    final_output_path = "final_cleaned_amount.png"

    cropped_path = crop_right_middle(input_image_path, intermediate_crop)
    largest_box = extract_largest_rectangle(cropped_path, largest_box_path)

    if largest_box:
        final_crop_left_portion(largest_box, final_output_path)
        return final_output_path
    else:
        print("❌ Cleaning failed: Could not find a valid region.")
        return None


# === Standalone usage ===
if __name__ == "__main__":
    input_image = "test6.tif"
    final_output = clean_amount_region_pipeline(input_image)
    if final_output:
        print(f"\n✅ Final cleaned image saved to: {final_output}")
