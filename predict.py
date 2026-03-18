import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading model...")

# ✅ Load class mapping
with open("classes.json", "r") as f:
    class_to_idx = json.load(f)

# 🔥 Reverse mapping (IMPORTANT)
idx_to_class = {v: k for k, v in class_to_idx.items()}

print("Class mapping:", idx_to_class)

# ✅ Load model
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load("deepfake_model.pth", map_location=device))
model = model.to(device)
model.eval()

# ✅ NO augmentation in prediction
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ✅ Load image
print("Loading image...")
img = Image.open("test.jpg").convert("RGB")
img = transform(img)
img = img.unsqueeze(0).to(device)

# ✅ Prediction
with torch.no_grad():
    outputs = model(img)

    probabilities = torch.softmax(outputs, dim=1)
    confidence, predicted = torch.max(probabilities, 1)

# ✅ Correct label
label = idx_to_class[predicted.item()]

print(f"Prediction: {label.upper()}")