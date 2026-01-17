import os
from PIL import Image
import cv2
import numpy as np


def extract_date_region(image_path: str, output_dir: str = None) -> str:
    """
    Extracts the top-right portion of the cheque and finds the largest rectangular region
    (useful for extracting handwritten date areas), removes lines, and saves digits-only result.

    Args:
        image_path (str): Path to the cheque image.
        output_dir (str, optional): Directory to store cropped images. Defaults to image's directory.

    Returns:
        str: Path to the digits-only image, or error message.
    """
    if not os.path.exists(image_path):
        return f"❌ File not found: {image_path}"

    if output_dir is None:
        output_dir = os.path.dirname(image_path)

    base_name = os.path.splitext(os.path.basename(image_path))[0]

    top_right_output_path = os.path.join(output_dir, f"{base_name}_top_right_crop.png")
    largest_rect_output_path = os.path.join(output_dir, f"{base_name}_largest_rect_crop.png")
    digits_output_path = os.path.join(output_dir, f"{base_name}_digits_only.png")

    try:
        # === LOAD IMAGE ===
        print("✅ Loading image...")
        image = Image.open(image_path)
        cv_image = np.array(image.convert("RGB"))
        height, width, _ = cv_image.shape

        # === STEP 1: CROP TOP-RIGHT REGION ===
        top = 0
        bottom = int(0.20 * height) - 15
        left = int(0.60 * width) + 100
        right = width

        top_right_crop = cv_image[top:bottom, left:right]
        cv2.imwrite(top_right_output_path, top_right_crop)
        print(f"🖼️ Top-right crop saved to: {top_right_output_path}")

        # === STEP 2: FIND BIGGEST RECTANGLE ===
        image2 = Image.open(top_right_output_path)
        cv_image2 = np.array(image2.convert("RGB"))
        gray = cv2.cvtColor(cv_image2, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        max_area = 0
        largest_cnt = None
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > max_area:
                max_area = area
                largest_cnt = cnt

        if largest_cnt is not None:
            x, y, w, h = cv2.boundingRect(largest_cnt)
            largest_crop = cv_image2[y:y + h, x:x + w]
            cv2.imwrite(largest_rect_output_path, largest_crop)
            print(f"🖼️ Largest rectangle crop saved to: {largest_rect_output_path}")
        else:
            return "⚠️ No large rectangular region found."

        # === STEP 3: REMOVE LINES FROM LARGEST RECTANGLE ===
        image3 = cv2.imread(largest_rect_output_path, cv2.IMREAD_GRAYSCALE)
        _, binary = cv2.threshold(image3, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Remove horizontal lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)

        # Remove vertical lines (optional)
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)

        # Combine both masks
        lines = cv2.add(horizontal_lines, vertical_lines)

        # Subtract lines from binary
        digits_only = cv2.subtract(binary, lines)

        # Invert back for black digits on white background
        result = cv2.bitwise_not(digits_only)
        cv2.imwrite(digits_output_path, result)
        print(f"✅ Saved digits-only image to: {digits_output_path}")

        return digits_output_path

    except Exception as e:
        return f"❌ Processing failed: {e}"


# === Standalone usage ===
if __name__ == "__main__":
    test_image = "test6.tif"
    result_path = extract_date_region(test_image)
    print(f"\n✅ Final output: {result_path}")
