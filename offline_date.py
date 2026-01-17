import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
from itertools import product

# ✅ Import your image cleaning pipeline
from image_extraction2 import extract_date_region

# ========== CNN Model ==========
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = self.fc_layer(x)
        return x

# ========== Preprocess Digit ==========
def preprocess_digit_safe(digit_img):
    h, w = digit_img.shape
    if h > w:
        new_h = 20
        new_w = int(w * (20.0 / h))
    else:
        new_w = 20
        new_h = int(h * (20.0 / w))

    resized = cv2.resize(digit_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    padded = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return padded

# ========== Final Wrapper Function ==========
def predict_date_from_cheque(raw_cheque_image_path, model_path="mnist_cnn.pth"):
    cleaned_image_path = extract_date_region(raw_cheque_image_path)
    if not os.path.exists(cleaned_image_path):
        print(f"❌ Failed to clean image: {cleaned_image_path}")
        return "N/A"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    img = cv2.imread(cleaned_image_path, cv2.IMREAD_GRAYSCALE)
    _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)
    thresh = cv2.dilate(thresh, np.ones((2, 2), np.uint8), iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    digit_bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect_ratio = w / float(h)

        if 30 < area < 5000 and 0.05 < aspect_ratio < 2.0:
            digit_bboxes.append((x, y, w, h))

    digit_bboxes = sorted(digit_bboxes, key=lambda b: b[0])
    os.makedirs("digits_extracted", exist_ok=True)
    predictions = []
    debug_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for i, (x, y, w, h) in enumerate(digit_bboxes):
        digit = thresh[y:y+h, x:x+w]
        digit = cv2.copyMakeBorder(digit, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
        clean_digit = preprocess_digit_safe(digit)

        cv2.imwrite(f"digits_extracted/digit_{i}.png", 255 - clean_digit)

        pil_img = Image.fromarray(clean_digit)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        input_tensor = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            _, pred = torch.max(output, 1)
            predictions.append(str(pred.item()))

        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(debug_img, str(pred.item()), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    cv2.imwrite("debug_detected_digits.png", debug_img)

    # Try to format as date
    if len(predictions) == 8:
        date_str = f"{predictions[0]}{predictions[1]}/{predictions[2]}{predictions[3]}/" \
                   f"{predictions[4]}{predictions[5]}{predictions[6]}{predictions[7]}"

        day = int(predictions[0] + predictions[1])
        month = int(predictions[2] + predictions[3])
        year = int(''.join(predictions[4:]))

        def try_digit_alternatives(original, alternatives):
            return [original] + [alt for alt in alternatives if alt != original]

        valid_date = 1 <= day <= 31 and 1 <= month <= 12 and year <= 2025

        if not valid_date:
            print("⚠️ Invalid date detected. Trying to correct digits...")
            digit_alternatives = {
                '0': ['7','6'],
                '2': ['3'],
                '3': ['2'],
                '6': ['5'],
                '8': ['0', '3', '6'],
                '9': ['0']
            }
            alt_lists = [try_digit_alternatives(d, digit_alternatives.get(d, [])) for d in predictions]
            for combo in product(*alt_lists):
                d, m, y = int(combo[0] + combo[1]), int(combo[2] + combo[3]), int(''.join(combo[4:]))
                if 1 <= d <= 31 and 1 <= m <= 12 and 1900 <= y <= 2025:
                    date_str = f"{combo[0]}{combo[1]}/{combo[2]}{combo[3]}/" \
                               f"{combo[4]}{combo[5]}{combo[6]}{combo[7]}"
                    print(f"✅ Corrected Date: {date_str}")
                    break
            else:
                print("❌ No valid date found with minor corrections.")
        else:
            print(f"\n✅ Predicted Date: {date_str}")
    else:
        print(f"\n⚠️ Warning: Expected 8 digits but got {len(predictions)}. Predicted: {''.join(predictions)}")
        date_str = "N/A"

    return date_str

# ========== Test Run ==========
if __name__ == "__main__":
    result = predict_date_from_cheque("test6.tif", model_path="mnist_cnn.pth")
    print("Final Predicted Date:", result)
