import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from utils import load_data, EmotionDataset, build_vocab
from model import EmotionModel
from sklearn.model_selection import train_test_split

DATA_PATH = "data/emotions.csv"
BATCH_SIZE = 32
EPOCHS = 5
EMBED_DIM = 50

df = load_data(DATA_PATH)

texts = df["text"].tolist()
labels = df["label"].tolist()

vocab = build_vocab(texts)

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

train_dataset = EmotionDataset(X_train, y_train, vocab)
test_dataset = EmotionDataset(X_test, y_test, vocab)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

num_classes = len(set(labels))
model = EmotionModel(len(vocab), EMBED_DIM, num_classes)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for x, y in train_loader:
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

model.eval()
correct = 0
total = 0
with torch.no_grad():
    for x, y in test_loader:
        outputs = model(x)
        _, predicted = torch.max(outputs, 1)
        total += y.size(0)
        correct += (predicted == y).sum().item()

accuracy = correct / total
print(f"Test Accuracy: {accuracy:.2f}")

torch.save(model.state_dict(), "emotion_model.pt")
print("Model saved as emotion_model.pt")
