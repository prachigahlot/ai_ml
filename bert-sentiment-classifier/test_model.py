# test_model.py
from transformers import pipeline
import torch

print("🧪 Testing the trained model...")

# Load your trained model
classifier = pipeline(
    "text-classification",
    model="./my-sentiment-model",
    tokenizer="bert-base-uncased"
)

# Test sentences
test_sentences = [
    "This movie was absolutely fantastic! Great acting and storyline.",
    "Terrible movie, waste of time. Poor acting and boring plot.",
    "It was okay, nothing special but not bad either.",
    "I loved every minute of this film, highly recommended!",
    "Boring and predictable, wouldn't watch again."
]

print("Testing the model with sample reviews:\n")

for i, sentence in enumerate(test_sentences, 1):
    result = classifier(sentence)[0]
    label = "👍 POSITIVE" if result['label'] == 'LABEL_1' else "👎 NEGATIVE"
    confidence = result['score']
    
    print(f"{i}. {sentence}")
    print(f"   → {label} (confidence: {confidence:.2%})")
    print()