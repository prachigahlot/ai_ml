from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Single text
text = "Identity is a dynamic construct."
tokens = tokenizer(text, return_tensors="pt")
print("Single text tokens:")
print(tokens)

# Batch processing
texts = [
    "Identity is dynamic.",
    "Language models are powerful.",
    "Tokenization is fundamental."
]
batch_tokens = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
print("\nBatch tokens:")
print(batch_tokens)