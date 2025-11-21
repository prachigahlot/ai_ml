# comprehensive_cnn_tutorial.py
import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

print("🔧 Setting up environment...")
print(f"TensorFlow Version: {tf.__version__}")

# 1. DATA LOADING AND EXPLORATION
print("\n📊 Loading CIFAR-10 dataset...")
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

print(f"Training images shape: {train_images.shape}")
print(f"Training labels shape: {train_labels.shape}")
print(f"Test images shape: {test_images.shape}")
print(f"Test labels shape: {test_labels.shape}")

# Class names for CIFAR-10
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

# 2. DATA EXPLORATION VISUALIZATION
print("\n📈 Exploring dataset...")
plt.figure(figsize=(15, 5))

# Plot some sample images
plt.subplot(1, 3, 1)
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(train_images[i])
    plt.title(class_names[train_labels[i][0]])
    plt.axis('off')
plt.suptitle('Sample Training Images')

# Plot label distribution
plt.subplot(1, 3, 2)
unique, counts = np.unique(train_labels, return_counts=True)
plt.bar(class_names, counts)
plt.title('Training Label Distribution')
plt.xticks(rotation=45)

# Plot pixel value distribution
plt.subplot(1, 3, 3)
plt.hist(train_images[0].flatten(), bins=50, alpha=0.7)
plt.title('Pixel Value Distribution (1st image)')
plt.xlabel('Pixel Value')
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# 3. DATA PREPROCESSING
print("\n🔧 Preprocessing data...")
# Normalize pixel values to [0, 1]
train_images = train_images.astype('float32') / 255.0
test_images = test_images.astype('float32') / 255.0

print(f"Pixel range after normalization: {train_images.min():.2f} to {train_images.max():.2f}")

# 4. MODEL ARCHITECTURE
print("\n🏗️ Building model architecture...")
model = models.Sequential([
    # First Convolutional Block
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3),
                 padding='same', name='conv1'),
    layers.MaxPooling2D((2, 2), name='pool1'),
    
    # Second Convolutional Block  
    layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2'),
    layers.MaxPooling2D((2, 2), name='pool2'),
    
    # Classification Block
    layers.Flatten(name='flatten'),
    layers.Dense(64, activation='relu', name='dense1'),
    layers.Dropout(0.5, name='dropout'),  # Prevents overfitting
    layers.Dense(10, activation='softmax', name='output')
])

print("Model Architecture:")
model.summary()

# 5. MODEL COMPILATION
print("\n⚙️ Compiling model...")
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 6. MODEL TRAINING
print("\n🚀 Training model...")
history = model.fit(
    train_images, train_labels,
    epochs=10,
    batch_size=32,
    validation_data=(test_images, test_labels),
    verbose=1
)

# 7. VISUALIZATION
print("\n📊 Creating visualizations...")

# Create a comprehensive visualization
plt.figure(figsize=(20, 5))

# Plot 1: Accuracy
plt.subplot(1, 4, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Loss
plt.subplot(1, 4, 2)
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Sample predictions
plt.subplot(1, 4, 3)
predictions = model.predict(test_images)
sample_indices = np.random.choice(len(test_images), 12, replace=False)

for i, idx in enumerate(sample_indices):
    plt.subplot(3, 4, i + 9)  # Adjust subplot position
    plt.imshow(test_images[idx])
    actual = class_names[test_labels[idx][0]]
    predicted = class_names[np.argmax(predictions[idx])]
    color = 'green' if actual == predicted else 'red'
    plt.title(f'A: {actual}\nP: {predicted}', color=color, fontsize=8)
    plt.axis('off')

# Plot 4: Confidence scores for one sample
plt.subplot(1, 4, 4)
sample_idx = sample_indices[0]
confidence_scores = predictions[sample_idx]
plt.barh(class_names, confidence_scores, color='skyblue')
plt.xlabel('Confidence Score')
plt.title('Prediction Confidence\nfor Sample Image')
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()

# 8. MODEL EVALUATION
print("\n📈 Evaluating model performance...")
test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=0)
print(f"🎯 Final Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"📉 Final Test Loss: {test_loss:.4f}")

# 9. DETAILED PREDICTION ANALYSIS
print("\n🔍 Detailed prediction analysis...")
y_pred = np.argmax(predictions, axis=1)
y_true = test_labels.flatten()

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# 10. CONFUSION MATRIX
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

print("\n✅ Tutorial completed! You've built and analyzed a complete CNN!")