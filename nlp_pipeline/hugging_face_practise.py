from transformers import pipeline

# 1. Sentiment Analysis Practice
print("=== Sentiment Analysis ===")
classifier = pipeline("sentiment-analysis")

# Test with different sentiments
test_texts = [
    "I am building an AI that understands identity.",
    "This is absolutely wonderful!",
    "I'm really frustrated with this code.",
    "The weather is normal today."
]

for text in test_texts:
    result = classifier(text)[0]
    print(f"'{text}' -> {result['label']} (confidence: {result['score']:.4f})")

# 2. Question Answering Practice
print("\n=== Question Answering ===")
qa_pipeline = pipeline("question-answering")

context = """
The Hugging Face Transformers library provides general-purpose architectures for 
natural language understanding and generation. It contains thousands of pre-trained 
models in over 100 languages. The library supports PyTorch, TensorFlow, and JAX.
"""

questions = [
    "What does Hugging Face provide?",
    "How many languages are supported?",
    "Which frameworks are supported?"
]

for question in questions:
    result = qa_pipeline(question=question, context=context)
    print(f"Q: {question}")
    print(f"A: {result['answer']} (score: {result['score']:.4f})\n")

# 3. Custom Model Selection
print("=== Custom Models ===")
# Use a specific model
specific_classifier = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

result = specific_classifier("This product is excellent!")
print(f"Custom model result: {result}")