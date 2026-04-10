import os
import copy
import numpy as np
import matplotlib.pyplot as plt
import itertools

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
exit()

from multiprocessing import freeze_support
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("========== KAN CIFAR-10 TRAINING STARTED ==========")

# ---------------------------------------------------
# Device
# ---------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------------------------------------------
# Config
# ---------------------------------------------------
batch_size = 128
epochs = 30
learning_rate = 0.001
num_classes = 10
best_model_path = "best_kan_cifar10.pth"

classes = (
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
)

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------
# Data transforms
# ---------------------------------------------------
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])

# ---------------------------------------------------
# Dataset
# ---------------------------------------------------
print("Loading CIFAR-10 dataset...")

trainset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform_train
)
testset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform_test
)

trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)

print("Dataset loaded successfully")
print("Train samples:", len(trainset))
print("Test samples :", len(testset))

# ---------------------------------------------------
# KAN Layer
# ---------------------------------------------------
class KANLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(KANLayer, self).__init__()

        self.linear = nn.Linear(in_features, out_features)

        self.poly2 = nn.Parameter(torch.randn(in_features, out_features) * 0.01)
        self.poly3 = nn.Parameter(torch.randn(in_features, out_features) * 0.01)

        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        linear_part = self.linear(x)
        poly2_part = torch.matmul(x ** 2, self.poly2)
        poly3_part = torch.matmul(x ** 3, self.poly3)
        return linear_part + poly2_part + poly3_part + self.bias

# ---------------------------------------------------
# CNN Feature Extractor + KAN Classifier
# This keeps the project mainly KAN-based
# ---------------------------------------------------
class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super(CNNFeatureExtractor, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # 32x32
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 16x16

            nn.Conv2d(32, 64, kernel_size=3, padding=1), # 16x16
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 8x8

            nn.Conv2d(64, 128, kernel_size=3, padding=1),# 8x8
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)                               # 4x4
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)  # 128*4*4 = 2048
        return x

class KANClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super(KANClassifier, self).__init__()

        self.extractor = CNNFeatureExtractor()

        self.fc_reduce = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.kan1 = KANLayer(512, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.3)

        self.kan2 = KANLayer(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.25)

        self.kan3 = KANLayer(128, num_classes)

    def forward(self, x):
        x = self.extractor(x)
        x = self.fc_reduce(x)

        x = self.kan1(x)
        x = torch.relu(self.bn1(x))
        x = self.drop1(x)

        x = self.kan2(x)
        x = torch.relu(self.bn2(x))
        x = self.drop2(x)

        x = self.kan3(x)
        return x

# ---------------------------------------------------
# Model
# ---------------------------------------------------
model = KANClassifier(num_classes=num_classes).to(device)
print(model)

# ---------------------------------------------------
# Loss / Optimizer / Scheduler
# ---------------------------------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

# ---------------------------------------------------
# Tracking
# ---------------------------------------------------
train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []

best_acc = 0.0
best_weights = copy.deepcopy(model.state_dict())

# ---------------------------------------------------
# Train function
# ---------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc

# ---------------------------------------------------
# Evaluate function
# ---------------------------------------------------
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc, y_true, y_pred

# ---------------------------------------------------
# Training loop
# ---------------------------------------------------
print("\nTraining started...\n")

for epoch in range(epochs):
    train_loss, train_acc = train_one_epoch(model, trainloader, criterion, optimizer, device)
    test_loss, test_acc, y_true, y_pred = evaluate(model, testloader, criterion, device)

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)

    scheduler.step()

    if test_acc > best_acc:
        best_acc = test_acc
        best_weights = copy.deepcopy(model.state_dict())
        torch.save(best_weights, best_model_path)

    print(f"Epoch [{epoch+1:02d}/{epochs}] | "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
          f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

print("\nTraining completed.")
print(f"Best Test Accuracy: {best_acc:.2f}%")
def main():
    # all your current code from dataset loading onward
    pass

if __name__ == "__main__":
    freeze_support()
    main()

# ---------------------------------------------------
# Load best model for final evaluation
# ---------------------------------------------------
model.load_state_dict(torch.load(best_model_path, map_location=device))
model.eval()

final_test_loss, final_test_acc, y_true, y_pred = evaluate(model, testloader, criterion, device)

# ---------------------------------------------------
# Metrics
# ---------------------------------------------------
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

print("\n========== FINAL EVALUATION METRICS ==========")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# ---------------------------------------------------
# Save metrics to text file
# ---------------------------------------------------
with open("results/final_metrics.txt", "w") as f:
    f.write("KAN Image Classification on CIFAR-10\n")
    f.write("===================================\n")
    f.write(f"Best Test Accuracy (%): {best_acc:.2f}\n")
    f.write(f"Accuracy : {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall   : {recall:.4f}\n")
    f.write(f"F1 Score : {f1:.4f}\n\n")

    f.write("Classification Report\n")
    f.write("=====================\n")
    f.write(classification_report(y_true, y_pred, target_names=classes, zero_division=0))

# ---------------------------------------------------
# Accuracy graph
# ---------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(train_accuracies, marker='o', label='Train Accuracy')
plt.plot(test_accuracies, marker='o', label='Test Accuracy')
plt.title('Train vs Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/accuracy_plot.png")
plt.show()

# ---------------------------------------------------
# Loss graph
# ---------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(train_losses, marker='o', label='Train Loss')
plt.plot(test_losses, marker='o', label='Test Loss')
plt.title('Train vs Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/loss_plot.png")
plt.show()

# ---------------------------------------------------
# Metrics bar graph
# ---------------------------------------------------
plt.figure(figsize=(8, 5))
metric_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
metric_values = [accuracy, precision, recall, f1]
plt.bar(metric_names, metric_values)
plt.title('Evaluation Metrics')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("results/metrics_plot.png")
plt.show()

# ---------------------------------------------------
# Confusion matrix
# ---------------------------------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(len(classes))
plt.xticks(tick_marks, classes, rotation=45)
plt.yticks(tick_marks, classes)

thresh = cm.max() / 2.0
for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
    plt.text(j, i, format(cm[i, j], 'd'),
             horizontalalignment="center",
             color="white" if cm[i, j] > thresh else "black")

plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.show()

# ---------------------------------------------------
# Save true and predicted labels
# ---------------------------------------------------
np.save("results/y_true.npy", np.array(y_true))
np.save("results/y_pred.npy", np.array(y_pred))

# ---------------------------------------------------
# Sample predictions
# ---------------------------------------------------
def imshow(img):
    img = img.cpu().numpy().transpose((1, 2, 0))
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2023, 0.1994, 0.2010])
    img = std * img + mean
    img = np.clip(img, 0, 1)
    return img

dataiter = iter(testloader)
images, labels = next(dataiter)

images_show = images[:8]
labels_show = labels[:8]

with torch.no_grad():
    outputs = model(images_show.to(device))
    _, preds = torch.max(outputs, 1)

preds = preds.cpu()

fig = plt.figure(figsize=(12, 6))
for i in range(8):
    ax = fig.add_subplot(2, 4, i + 1)
    ax.imshow(imshow(images_show[i]))
    ax.set_title(f"T: {classes[labels_show[i]]}\nP: {classes[preds[i]]}")
    ax.axis("off")

plt.suptitle("KAN CIFAR-10 Prediction Results")
plt.tight_layout()
plt.savefig("results/sample_predictions.png")
plt.show()

print("\nSaved files inside 'results/' folder:")
print("- accuracy_plot.png")
print("- loss_plot.png")
print("- metrics_plot.png")
print("- confusion_matrix.png")
print("- sample_predictions.png")
print("- final_metrics.txt")
print("- y_true.npy")
print("- y_pred.npy")
print(f"- {best_model_path}")

print("\n========== ALL DONE ==========")
