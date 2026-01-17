import cv2
import numpy as np

def final_crop_left_portion(input_path: str, output_path: str, fraction_to_remove: float = 1/5) -> None:
    """
    Crops the left portion of an image by a given fraction, removes lines, and saves the result.

    Parameters:
    - input_path (str): Path to the input image.
    - output_path (str): Path where the cropped image will be saved.
    - fraction_to_remove (float): Fraction of the width to remove from the left (default is 1/5).
    """
    # Read the image
    image = cv2.imread(input_path)

    # Check if image was loaded successfully
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {input_path}")

    # Get image dimensions
    height, width, _ = image.shape

    # Calculate crop starting point
    start_x = int(width * fraction_to_remove)

    # Crop the image (remove left part)
    cropped_image = image[:, start_x:]

    # === Line removal logic ===
    gray = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Remove horizontal lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)

    # Remove vertical lines
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)

    # Combine and subtract lines
    lines = cv2.add(horizontal_lines, vertical_lines)
    cleaned = cv2.subtract(binary, lines)

    # Invert back to black text on white background
    final_result = cv2.bitwise_not(cleaned)

    # Save the processed image
    cv2.imwrite(output_path, final_result)
    print(f"Cropped and cleaned image saved to {output_path}")


# === Standalone usage ===
if __name__ == "__main__":
    input_image = "largest_box.jpg"
    output_image = "cropped_image.png"
    final_crop_left_portion(input_image, output_image)
