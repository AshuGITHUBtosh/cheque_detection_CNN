import base64
import requests
from amount_extraction import crop_right_middle, extract_largest_rectangle
from final_preprocess import final_crop_left_portion

# === CONFIG ===
API_KEY = "1234AIzaSyCt2jQl1aEY2fDVHgkAYBjSHXyqjANwxpk"
PROMPT = "This time I have provided you with a handwritten number. Can you tell what is the number? keep in mind that in some images there is a / - at the end, so if you see a - or any horizontal line at the end of digits  then don't count it and the symbol before it will most probably will be a / and you might think it as 1, in the output only show the amount and nothing else please"


# === IMAGE PATHS ===
image_path = "/home/ashutosh/Desktop/cheque_detection/amount_detection/date.tif"
mid_right_path = "/home/ashutosh/Desktop/cheque_detection/amount_detection/mid_right_crop.png"
largest_rect_path = "/home/ashutosh/Desktop/cheque_detection/amount_detection/largest_rectangle_crop.png"
final_largest_rect_path = "/home/ashutosh/Desktop/cheque_detection/amount_detection/final_cropped_amount.png"


def extract_handwritten_amount(image_path=image_path) -> str:
    """
    Extract handwritten amount from cheque and return Gemini's interpretation.
    Returns:
        str: The interpreted handwritten number as text, or error message.
    """

    # === Preprocess Image ===
    crop_right_middle(image_path, mid_right_path)
    extract_largest_rectangle(mid_right_path, largest_rect_path)
    final_crop_left_portion(largest_rect_path, final_largest_rect_path)

    # === Encode Image ===
    try:
        with open(final_largest_rect_path, "rb") as image_file:
            image_bytes = image_file.read()
            image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    except FileNotFoundError:
        return "Final cropped image not found."

    # === Gemini API Request ===
    endpoint = f"https://generativelanguage.googleapis.com/v1/models/gemini-1.5-flash:generateContent?key={API_KEY}"
    headers = {"Content-Type": "application/json"}
    data = {
        "contents": [
            {
                "parts": [
                    {"text": PROMPT},
                    {
                        "inline_data": {
                            "mime_type": "image/png",  # update if needed
                            "data": image_base64
                        }
                    }
                ]
            }
        ]
    }

    response = requests.post(endpoint, headers=headers, json=data)

    if response.status_code == 200:
        try:
            result = response.json()
            return result["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            return f"Unexpected response structure: {response.json()}"
    else:
        return f"Error {response.status_code}: {response.text}"


# === Standalone Run ===
if __name__ == "__main__":
    output = extract_handwritten_amount()
    print("\n=== Model Output ===")
    print(output)
