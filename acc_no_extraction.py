from PIL import Image
import cv2
import numpy as np
import os

def crop_left_middle(image_path, output_path, crop_height_ratio=0.15, width_end_ratio=0.40):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"❌ File not found: {image_path}")

    image = Image.open(image_path)
    cv_image = np.array(image.convert("RGB"))
    height, width, _ = cv_image.shape

    crop_height = int(crop_height_ratio * height)
    top = (height - crop_height) // 2 + 20
    bottom = top + crop_height
    left = 0
    right = int(width_end_ratio * width)

    left_middle_crop = cv_image[top:bottom, left:right]
    cv2.imwrite(output_path, left_middle_crop)
    print(f"🖼️ Left-middle crop saved to: {output_path}")
    return output_path


def extract_longest_rectangle(image_path, output_path):
    image = Image.open(image_path)
    cv_image = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"[DEBUG] Found {len(contours)} contours")

    max_side = 0
    longest_cnt = None
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        side_length = max(w, h)  # Longest side of the rectangle
        if side_length > max_side:
            max_side = side_length
            longest_cnt = cnt

    if longest_cnt is not None:
        x, y, w, h = cv2.boundingRect(longest_cnt)
        longest_crop = cv_image[y:y+h, x:x+w]
        cv2.imwrite(output_path, longest_crop)
        print(f"🖼️ Longest rectangle crop saved to: {output_path}")
        return output_path
    else:
        print("⚠️ No large rectangular region found.")
        return None

# === Run the code ===
if __name__ == "__main__":
    cropped_path = crop_left_middle("bw_output.jpg", "right_middle.jpg")
    extract_longest_rectangle(cropped_path, "longest_box.jpg")
