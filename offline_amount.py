import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

# ✅ Import the amount cleaning pipeline
from amount_extraction import clean_amount_region_pipeline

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
def preprocess_digit(digit_img):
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

# ========== Predict Digits from Cleaned Amount Image ==========
def predict_digits_from_amount(image_path, model_path="mnist_cnn.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)

    cv2.imwrite("debug_thresh_amount.png", thresh)
    kernel = np.ones((2, 2), np.uint8)
    eroded = cv2.erode(thresh, kernel, iterations=1)
    cv2.imwrite("debug_eroded_amount.png", eroded)

    contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    digit_bboxes = []

    print(f"\n[INFO] Found {len(contours)} contours. Evaluating...")

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect_ratio = w / float(h)

        print(f"  -> x={x}, y={y}, w={w}, h={h}, area={area:.1f}, aspect={aspect_ratio:.2f}")

        if w > 200 and h > 50:
            print("  ⚠️ Skipping large bounding box (likely the whole box)")
            continue

        if 30 < area < 5000 and 0.1 < aspect_ratio < 2.5 and h > 10 and w > 3:
            digit_bboxes.append((x, y, w, h))

    digit_bboxes = sorted(digit_bboxes, key=lambda b: b[0])
    os.makedirs("amount_digits", exist_ok=True)
    predictions = []
    debug_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for i, (x, y, w, h) in enumerate(digit_bboxes):
        digit = thresh[y:y+h, x:x+w]
        digit = cv2.copyMakeBorder(digit, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
        clean_digit = preprocess_digit(digit)
        cv2.imwrite(f"amount_digits/digit_{i}.png", 255 - clean_digit)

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

        cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(debug_img, str(pred.item()), (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)

    cv2.imwrite("debug_amount_detected.png", debug_img)
    print(f"\n✅ Predicted Amount Digits: {predictions}")
    return predictions

# ========== FINAL WRAPPER FUNCTION ==========
def predict_amount_from_cheque(image_path: str, model_path="mnist_cnn.pth"):
    cleaned_path = clean_amount_region_pipeline(image_path)
    if cleaned_path:
        return predict_digits_from_amount(cleaned_path, model_path)
    else:
        print("❌ Could not clean image.")
        return []

# ========== Run Example ==========
if __name__ == "__main__":
    result = predict_amount_from_cheque("test6.tif", model_path="mnist_cnn.pth")
    print("\nFinal Amount Prediction:", result)
