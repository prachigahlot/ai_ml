from transformers import AutoTokenizer, AutoModel
import torch

def analyze_text(text, model_name="bert-base-uncased"):
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    # Tokenize
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    
    # Get embeddings
    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.last_hidden_state
    
    # Analysis
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    
    print(f"Text: {text}")
    print(f"Tokens: {tokens}")
    print(f"Token IDs: {inputs['input_ids'].tolist()}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Number of tokens: {len(tokens)}")
    print("-" * 50)
    
    return tokens, embeddings

# Test with different texts
texts = [
    "Identity is dynamic.",
    "The quick brown fox jumps over the lazy dog.",
    "Natural Language Processing transforms text into understanding."
]

for text in texts:
    analyze_text(text)