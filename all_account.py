import cv2
import pytesseract
import os
from acc_no_extraction import crop_left_middle, extract_longest_rectangle
from final_preprocess_account import final_crop_no_portion

def remove_boxes(image):
    """
    Removes rectangular boxes from the image by detecting contours and filling them.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h)

        # If it's a large box-like rectangle (adjust thresholds as needed)
        if w > 50 and h > 15 and aspect_ratio > 2:
            cv2.drawContours(image, [cnt], -1, (255, 255, 255), thickness=cv2.FILLED)

    return image

def extract_account_number(image_path: str) -> str:
    """
    Extracts the account number from the given cheque image using OCR after preprocessing,
    box removal, and side cropping.

    Args:
        image_path (str): Path to the input cheque image containing the account number.

    Returns:
        str: The extracted account number digits.
    """
    # === Dynamic intermediate paths ===
    base_dir = os.path.dirname(image_path)
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    mid_left_path = os.path.join(base_dir, f"{base_name}_mid_left.png")
    largest_rect_path = os.path.join(base_dir, f"{base_name}_largest_rect.png")
    final_crop_path = os.path.join(base_dir, f"{base_name}_final_crop.png")

    # === PREPROCESSING ===
    crop_left_middle(image_path, mid_left_path)
    extract_longest_rectangle(mid_left_path, largest_rect_path)
    final_crop_no_portion(largest_rect_path, final_crop_path)

    # === OCR (Tesseract) ===
    try:
        image = cv2.imread(final_crop_path)
        if image is None:
            return "Error: Final cropped image could not be read."

        # === NEW: Remove 10px from left and right ===
        h, w, _ = image.shape
        image = image[:, 5:w-5]

        # === Remove any box outlines ===
        cleaned_image = remove_boxes(image)

        gray = cv2.cvtColor(cleaned_image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Only recognize digits
        custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789'
        extracted_text = pytesseract.image_to_string(thresh, config=custom_config)

        return extracted_text.strip()

    except Exception as e:
        return f"OCR failed: {e}"
