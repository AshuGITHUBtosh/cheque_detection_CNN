import cv2

def final_crop_no_portion(input_path: str, output_path: str, fraction_to_remove: float = 1/4) -> None:
    """
    Crops the left portion of an image by a given fraction and saves the result.

    Parameters:
    - input_path (str): Path to the input image.
    - output_path (str): Path where the cropped image will be saved.
    - fraction_to_remove (float): Fraction of the width to remove from the left (default is 1/3).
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

    # Save the cropped image
    cv2.imwrite(output_path, cropped_image)
    print(f"Cropped image saved to {output_path}")

# === Standalone usage ===
if __name__ == "__main__":
    input_image = "largest_rectangle_crop.png"
    output_image = "cropped_image.png"
    final_crop_no_portion(input_image, output_image)