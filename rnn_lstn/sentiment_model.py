# sentiment_model.py

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
import numpy as np

print("🔧 Setting up Sentiment Analysis Model...")
print("TensorFlow version:", tf.__version__)

# Sample data - positive (1) and negative (0) sentiments
texts = [
    "I love AI research", 
    "I hate bugs", 
    "This is amazing", 
    "I feel sad",
    "This is great",
    "I feel terrible",
    "Wonderful experience",
    "Awful day today"
]
labels = [1, 0, 1, 0, 1, 0, 1, 0]  # 1=Positive, 0=Negative

print(f"\n📊 Training Data: {len(texts)} samples")
for i, (text, label) in enumerate(zip(texts, labels)):
    sentiment = "😊 Positive" if label == 1 else "😔 Negative"
    print(f"  {i+1}. '{text}' → {sentiment}")

# Step 1: Tokenization - Convert words to numbers
print("\n🔤 Step 1: Tokenizing words...")
tokenizer = Tokenizer(num_words=1000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)

# Show word mapping
word_index = tokenizer.word_index
print(f"Vocabulary size: {len(word_index)} words")
print("Word to number mapping:")
for i, (word, num) in enumerate(list(word_index.items())[:8]):
    print(f"  '{word}' → {num}")

# Convert texts to sequences of numbers
sequences = tokenizer.texts_to_sequences(texts)
print(f"\nTexts converted to sequences:")
for text, seq in zip(texts, sequences):
    print(f"  '{text}' → {seq}")

# Step 2: Padding - Make all sequences same length
print("\n📏 Step 2: Padding sequences...")
padded_sequences = pad_sequences(sequences, maxlen=10, padding='post')
print("Padded sequences (all length 10):")
for i, (seq, padded) in enumerate(zip(sequences, padded_sequences)):
    print(f"  {seq} → {padded}")

# Step 3: Build the Neural Network
print("\n🧠 Step 3: Building Neural Network...")
model = Sequential([
    # Embedding layer: converts word numbers to dense vectors
    Embedding(
        input_dim=1000,    # Size of vocabulary
        output_dim=16,     # Each word becomes a 16-dimensional vector
        input_length=10    # Length of input sequences
    ),
    
    # LSTM layer: understands sequence and context
    LSTM(32, activation='tanh'),  # 32 memory units
    
    # Output layer: final sentiment decision
    Dense(1, activation='sigmoid')  # Output 0-1 (negative-positive)
])

print("✅ Model architecture built!")

# Compile the model
print("\n⚙️ Step 4: Compiling model...")
model.compile(
    loss='binary_crossentropy',  # How to measure errors
    optimizer='adam',            # How to learn from errors
    metrics=['accuracy']         # What to track
)

# Show model summary
print("\n📋 Model Summary:")
model.summary()

# Step 5: Train the model
print("\n🎯 Step 5: Training model...")
print("Starting training (10 epochs)...")

history = model.fit(
    padded_sequences, 
    labels, 
    epochs=10,
    verbose=1
)

print("✅ Training completed!")

# Step 6: Test the model with new examples
print("\n🧪 Step 6: Testing with new sentences...")

test_sentences = [
    "I love this so much",      # Should be positive
    "This is terrible",         # Should be negative  
    "I feel happy today",       # Should be positive
    "I hate everything",        # Should be negative
    "Amazing work",             # Should be positive
    "So sad right now"          # Should be negative
]

print("Testing predictions:")
print("-" * 50)

for test_sentence in test_sentences:
    # Process the test sentence same as training data
    test_sequence = tokenizer.texts_to_sequences([test_sentence])
    test_padded = pad_sequences(test_sequence, maxlen=10, padding='post')
    
    # Make prediction
    prediction = model.predict(test_padded, verbose=0)
    sentiment_score = prediction[0][0]
    
    # Interpret results
    if sentiment_score > 0.6:
        sentiment = "😊 POSITIVE"
        confidence = sentiment_score
    elif sentiment_score < 0.4:
        sentiment = "😔 NEGATIVE" 
        confidence = 1 - sentiment_score
    else:
        sentiment = "😐 NEUTRAL"
        confidence = abs(sentiment_score - 0.5) * 2
    
    print(f"📝 '{test_sentence}'")
    print(f"   Score: {sentiment_score:.4f} → {sentiment}")
    print(f"   Confidence: {confidence:.2%}")
    print()

# Additional: Show how to use the model
print("\n💡 How to use this model for new predictions:")
print("""
# For new text:
new_text = ["Your text here"]
sequence = tokenizer.texts_to_sequences(new_text)
padded = pad_sequences(sequence, maxlen=10, padding='post')
prediction = model.predict(padded)

if prediction[0][0] > 0.5:
    print("Positive sentiment! 😊")
else:
    print("Negative sentiment! 😔")
""")

print("\n🎉 Model is ready! You can now modify the test sentences above.")