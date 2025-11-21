#!/usr/bin/env python3
"""
Complete Transformer Demo for Beginners
This script demonstrates BERT for sentiment analysis and GPT-2 for text generation
"""

# Import necessary libraries
from transformers import pipeline, AutoModel, AutoTokenizer
import torch
import matplotlib.pyplot as plt
import numpy as np

def setup_environment():
    """Check if we have GPU available"""
    print("🔧 Setting up environment...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    return device

def sentiment_analysis_demo():
    """
    DEMO 1: Sentiment Analysis with BERT
    BERT is like a super-smart reader that understands emotions in text
    """
    print("\n" + "="*50)
    print("🎭 DEMO 1: SENTIMENT ANALYSIS WITH BERT")
    print("="*50)
    
    # Create a sentiment analyzer - this uses BERT behind the scenes
    print("Loading sentiment analysis pipeline...")
    analyzer = pipeline("sentiment-analysis")
    
    # Test sentences
    test_sentences = [
        "I feel confident designing intelligent systems!",
        "This is absolutely terrible and I hate it!",
        "The weather is okay today, nothing special.",
        "I'm not sure how I feel about this situation."
    ]
    
    print("\n🤖 BERT's Analysis:")
    for sentence in test_sentences:
        result = analyzer(sentence)[0]
        print(f"📝 Sentence: '{sentence}'")
        print(f"   → Label: {result['label']}, Confidence: {result['score']:.4f}")
        print()

def text_generation_demo():
    """
    DEMO 2: Text Generation with GPT-2
    GPT-2 is like a creative writing assistant that continues your thoughts
    """
    print("\n" + "="*50)
    print("🎨 DEMO 2: TEXT GENERATION WITH GPT-2")
    print("="*50)
    
    print("Loading GPT-2 text generation pipeline...")
    generator = pipeline("text-generation", model="gpt2")
    
    # Prompts for GPT-2 to continue
    prompts = [
        "The future of identity-aware AI is",
        "Once upon a time in a digital world,",
        "If I could teach an AI one thing, it would be"
    ]
    
    print("\n🧠 GPT-2's Creative Writing:")
    for prompt in prompts:
        print(f"\n📝 Prompt: '{prompt}'")
        generated_text = generator(
            prompt,
            max_length=50,           # Maximum total length
            num_return_sequences=1,  # Number of completions to generate
            temperature=0.7,         # Creativity level (0.0-1.0)
            do_sample=True           # Use sampling instead of greedy decoding
        )[0]['generated_text']
        
        print(f"🔄 Completion: {generated_text}")

def attention_analysis_demo():
    """
    DEMO 3: Understanding BERT's Attention Mechanism
    This shows how the model 'pays attention' to different words
    """
    print("\n" + "="*50)
    print("🔍 DEMO 3: ATTENTION MECHANISM ANALYSIS")
    print("="*50)
    
    print("Loading BERT model and tokenizer...")
    
    # Load tokenizer (text → numbers converter)
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    # Load model with attention outputs enabled
    model = AutoModel.from_pretrained(
        "bert-base-uncased", 
        output_attentions=True  # This tells the model to return attention weights
    )
    
    # Sample sentence for analysis
    sentence = "Identity is dynamic and complex"
    print(f"\nAnalyzing sentence: '{sentence}'")
    
    # Tokenize the input (convert text to numbers)
    inputs = tokenizer(sentence, return_tensors="pt")
    print(f"Tokenized input: {inputs}")
    
    # Convert token IDs back to readable tokens
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    print(f"Tokens: {tokens}")
    
    # Run the model
    print("\nRunning model inference...")
    with torch.no_grad():  # Disable gradient calculation for inference
        outputs = model(**inputs)
    
    # Extract attention weights
    attentions = outputs.attentions
    
    print(f"\n📊 Attention Analysis Results:")
    print(f"Number of layers: {len(attentions)}")
    print(f"Number of attention heads per layer: {attentions[0].shape[1]}")
    print(f"Attention matrix shape per head: {attentions[0].shape[2:]}")  # [seq_len, seq_len]
    
    return attentions, tokens, sentence

def visualize_attention(attentions, tokens, sentence, layer_num=0):
    """
    Create visualization of attention weights
    """
    print(f"\n📈 Visualizing Attention from Layer {layer_num}")
    
    # Get attention weights from specified layer
    # Shape: [batch_size, num_heads, seq_len, seq_len]
    layer_attention = attentions[layer_num][0]  # Remove batch dimension
    
    # Create a figure with subplots for each attention head
    num_heads = layer_attention.shape[0]
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle(f'BERT Attention Weights - Layer {layer_num}\nSentence: "{sentence}"', fontsize=16)
    
    for head in range(num_heads):
        row, col = head // 4, head % 4
        ax = axes[row, col]
        
        # Get attention weights for this head
        attention_weights = layer_attention[head].detach().numpy()
        
        # Create heatmap
        im = ax.imshow(attention_weights, cmap='viridis', aspect='auto')
        
        # Set labels
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45)
        ax.set_yticklabels(tokens)
        ax.set_title(f'Head {head}')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, shrink=0.6)
    
    plt.tight_layout()
    plt.savefig('attention_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Show specific attention patterns
    print("\n🔍 Interesting Attention Patterns:")
    analyze_specific_attention(layer_attention, tokens)

def analyze_specific_attention(attention_weights, tokens):
    """Analyze specific attention patterns"""
    # Look at head 0 (often captures basic syntactic relationships)
    head_0 = attention_weights[0].detach().numpy()
    
    print(f"\nAttention from '[CLS]' token (overall sentence representation):")
    for i, token in enumerate(tokens):
        score = head_0[0, i]  # How much [CLS] attends to each token
        print(f"  {token:>10}: {score:.4f}")
    
    print(f"\nAttention to 'dynamic' token:")
    dynamic_idx = tokens.index('dynamic')
    for i, token in enumerate(tokens):
        score = head_0[dynamic_idx, i]  # How much 'dynamic' attends to other tokens
        print(f"  {token:>10}: {score:.4f}")

def advanced_analysis():
    """Additional analysis for curious learners"""
    print("\n" + "="*50)
    print("🚀 ADVANCED ANALYSIS")
    print("="*50)
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased", output_attentions=True)
    
    # Compare different sentences
    sentences = [
        "The cat sat on the mat",
        "The dog slept on the floor",
        "Identity changes over time"
    ]
    
    print("\n🔬 Comparing Attention Across Different Sentences:")
    for sentence in sentences:
        inputs = tokenizer(sentence, return_tensors="pt")
        tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Get average attention from first layer
        avg_attention = outputs.attentions[0].mean(dim=1)[0]  # Average over heads
        
        print(f"\nSentence: '{sentence}'")
        print(f"Tokens: {tokens}")
        print(f"Attention matrix shape: {avg_attention.shape}")

def main():
    """Main function to run all demos"""
    print("🤖 TRANSFORMER MODEL DEMONSTRATION")
    print("A complete guide to understanding BERT and GPT-2")
    
    # Setup
    device = setup_environment()
    
    try:
        # Run demos
        sentiment_analysis_demo()
        text_generation_demo()
        attentions, tokens, sentence = attention_analysis_demo()
        visualize_attention(attentions, tokens, sentence)
        advanced_analysis()
        
        print("\n" + "🎉 DEMO COMPLETED SUCCESSFULLY!")
        print("📁 Check the generated 'attention_visualization.png' file")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        print("💡 Troubleshooting tips:")
        print("   - Check your internet connection for model downloads")
        print("   - Ensure you have enough disk space (models are large)")
        print("   - Try running with CPU if GPU has issues")

if __name__ == "__main__":
    main()