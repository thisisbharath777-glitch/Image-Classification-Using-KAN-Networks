import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import os

# ---------------------------------------
# PAGE CONFIG
# ---------------------------------------
st.set_page_config(
    page_title="Image Classification using KAN Networks",
    layout="centered",
    page_icon="🧠"
)

# ---------------------------------------
# 🔥 NEXT LEVEL UI STYLE
# ---------------------------------------
st.markdown("""
<style>

/* 🌈 Animated Background */
.stApp {
    background: linear-gradient(-45deg, #141e30, #243b55, #1f4037, #99f2c8);
    background-size: 400% 400%;
    animation: gradient 12s ease infinite;
    color: white;
}

@keyframes gradient {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* 🧠 Title */
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #ffffff;
}

/* Subtitle */
.subtitle {
    text-align: center;dir
            
    font-size: 18px;
    color: #ddd;
    margin-bottom: 20px;
}

/* 📦 Glass Upload */
.stFileUploader {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(10px);
    padding: 15px;
    border-radius: 15px;
    border: 1px solid rgba(255,255,255,0.2);
}

/* 🎯 Prediction Cards */
.card {
    background: rgba(255,255,255,0.1);
    backdrop-filter: blur(15px);
    padding: 20px;
    border-radius: 20px;
    text-align: center;
    color: white;
    transition: 0.3s;
    box-shadow: 0px 6px 20px rgba(0,0,0,0.4);
}

.card:hover {
    transform: scale(1.08);
    background: linear-gradient(135deg, #ff6a00, #ee0979);
}

/* Progress Bar */
.progress-bar {
    height: 10px;
    border-radius: 10px;
    background: linear-gradient(90deg, #00c6ff, #0072ff);
}

/* Footer */
.footer {
    text-align: center;
    margin-top: 30px;
    color: #ccc;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------
# CONFIG
# ---------------------------------------
MODEL_PATH = "results/best_kan_cifar10.pth"

classes = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ---------------------------------------
# KAN LAYER
# ---------------------------------------
class KANLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.poly2 = nn.Parameter(torch.randn(in_features, out_features) * 0.005)
        self.poly3 = nn.Parameter(torch.randn(in_features, out_features) * 0.005)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return (
            self.linear(x)
            + torch.matmul(x ** 2, self.poly2)
            + torch.matmul(x ** 3, self.poly3)
            + self.bias
        )

# ---------------------------------------
# CNN EXTRACTOR
# ---------------------------------------
class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        x = self.features(x)
        return torch.flatten(x, 1)

# ---------------------------------------
# MODEL
# ---------------------------------------
class KANClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.extractor = CNNFeatureExtractor()

        self.fc_reduce = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.kan1 = KANLayer(512, 256)
        self.bn1 = nn.BatchNorm1d(256)

        self.kan2 = KANLayer(256, 128)
        self.bn2 = nn.BatchNorm1d(128)

        self.kan3 = KANLayer(128, num_classes)

    def forward(self, x):
        x = self.extractor(x)
        x = self.fc_reduce(x)
        x = torch.relu(self.bn1(self.kan1(x)))
        x = torch.relu(self.bn2(self.kan2(x)))
        x = self.kan3(x)
        return x

# ---------------------------------------
# LOAD MODEL
# ---------------------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("❌ Model not found")
        return None

    model = KANClassifier()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

model = load_model()

# ---------------------------------------
# TRANSFORM
# ---------------------------------------
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])

# ---------------------------------------
# UI HEADER
# ---------------------------------------
st.markdown('<div class="title">🧠 Image Classification using KAN Networks</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload image & get smart predictions 🚀</div>', unsafe_allow_html=True)

if model is None:
    st.stop()

st.success("✅ Model loaded successfully")

uploaded_file = st.file_uploader("📂 Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    # Centered small image
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.image(image, width=250)

    img = transform(image).unsqueeze(0)

    with st.spinner("🔍 Predicting..."):
        with torch.no_grad():
            outputs = model(img)
            probs = torch.softmax(outputs, dim=1)
            top_probs, top_idxs = torch.topk(probs, 3)

    st.markdown("### 🔝 Top Predictions")

    for i in range(3):
        label = classes[top_idxs[0][i].item()]
        confidence = top_probs[0][i].item() * 100

        st.markdown(f"""
        <div class="card">
            <h3>#{i+1} {label}</h3>
            <h2>{confidence:.2f}%</h2>
            <div style="background:#333; border-radius:10px;">
                <div class="progress-bar" style="width:{confidence}%"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------
# FOOTER
# ---------------------------------------
st.markdown('<div class="footer">🚀 Powered by CNN + KAN Model</div>', unsafe_allow_html=True)