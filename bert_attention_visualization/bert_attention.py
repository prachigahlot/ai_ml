# bert_attention.py

# Import required libraries
from transformers import BertTokenizer, BertModel
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("✅ Libraries imported successfully!")

# Set up matplotlib for better visualization
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['figure.dpi'] = 100

def load_model_and_tokenizer():
    """Load BERT model and tokenizer"""
    print("🔄 Loading BERT model and tokenizer...")
    
    # Load pre-trained BERT tokenizer and model
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertModel.from_pretrained('bert-base-uncased', 
                                     output_attentions=True)  # We want attention weights
    
    # Set model to evaluation mode
    model.eval()
    
    print("✅ Model and tokenizer loaded successfully!")
    return tokenizer, model

def tokenize_text(tokenizer, sentence):
    """Tokenize input text and show the process"""
    print(f"\n📝 Original sentence: '{sentence}'")
    
    # Tokenize the sentence
    inputs = tokenizer(sentence, return_tensors='pt')
    
    # Convert token IDs back to tokens to see what BERT sees
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    
    print(f"🔤 Tokenized sentence: {tokens}")
    print(f"📊 Input tensor shape: {inputs['input_ids'].shape}")
    
    return inputs, tokens

def get_attention_weights(model, inputs):
    """Run the model and extract attention weights"""
    print("\n🔄 Running model to get attention weights...")
    
    # No gradient calculation needed (faster inference)
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Extract attention weights from all layers
    attentions = outputs.attentions
    
    print(f"📈 Number of layers: {len(attentions)}")
    print(f"🎯 Number of attention heads per layer: {attentions[0].shape[1]}")
    print(f"🔢 Attention tensor shape per layer: {attentions[0].shape}")
    
    return attentions

def plot_basic_attention(attentions, layer_idx=-1, head_idx=0):
    """Create a basic attention heatmap"""
    print(f"\n📊 Plotting attention for Layer {layer_idx}, Head {head_idx}...")
    
    # Get attention weights for specific layer and head
    attention_weights = attentions[layer_idx][0][head_idx].detach().numpy()
    
    # Create heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(attention_weights, cmap='viridis', cbar_kws={'label': 'Attention Weight'})
    plt.title(f"BERT Attention Map\n(Layer {layer_idx}, Head {head_idx})")
    plt.xlabel("To Token Position")
    plt.ylabel("From Token Position")
    plt.tight_layout()
    plt.show()


def plot_enhanced_attention(attentions, tokens, layer_idx=-1, head_idx=0):
    """Create enhanced attention heatmap with token labels"""
    print(f"\n🎨 Creating enhanced visualization for Layer {layer_idx}, Head {head_idx}...")
    
    # Get attention weights
    attention_weights = attentions[layer_idx][0][head_idx].detach().numpy()
    
    # Create the plot
    plt.figure(figsize=(12, 10))
    
    # Create heatmap with token labels
    ax = sns.heatmap(attention_weights, 
                    xticklabels=tokens,
                    yticklabels=tokens,
                    cmap='viridis',
                    square=True,
                    cbar_kws={'label': 'Attention Weight', 'shrink': 0.8})
    
    plt.title(f"BERT Attention Map\n(Layer {layer_idx}, Head {head_idx})", fontsize=16, pad=20)
    plt.xlabel("To Tokens", fontsize=12)
    plt.ylabel("From Tokens", fontsize=12)
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.show()

def plot_multiple_attentions(attentions, tokens):
    """Compare attention across different layers and heads"""
    print("\n🔍 Comparing multiple attention patterns...")
    
    # Define which layers and heads to visualize
    configurations = [
        (0, 0, "First Layer, Head 0"),
        (6, 0, "Middle Layer (6), Head 0"), 
        (-1, 0, "Last Layer, Head 0"),
        (-1, 5, "Last Layer, Head 5")
    ]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()
    
    for idx, (layer_idx, head_idx, title) in enumerate(configurations):
        # Get attention weights
        attention_weights = attentions[layer_idx][0][head_idx].detach().numpy()
        
        # Create heatmap
        sns.heatmap(attention_weights,
                   xticklabels=tokens,
                   yticklabels=tokens,
                   cmap='viridis',
                   square=True,
                   ax=axes[idx],
                   cbar_kws={'shrink': 0.7})
        
        axes[idx].set_title(title, fontsize=14, pad=15)
        axes[idx].set_xlabel("To Tokens")
        axes[idx].set_ylabel("From Tokens")
        axes[idx].tick_params(axis='x', rotation=45)
        axes[idx].tick_params(axis='y', rotation=0)
    
    plt.suptitle("BERT Attention Patterns Across Layers and Heads", fontsize=18, y=0.95)
    plt.tight_layout()
    plt.show()

def main():
    """Main function to run the BERT attention visualization"""
    print("🚀 Starting BERT Attention Visualization Project")
    print("=" * 50)
    
    # Your input sentence
    sentence = "Prachi loves building intelligent identity systems."
    
    try:
        # Step 1: Load model and tokenizer
        tokenizer, model = load_model_and_tokenizer()
        
        # Step 2: Tokenize text
        inputs, tokens = tokenize_text(tokenizer, sentence)
        
        # Step 3: Get attention weights
        attentions = get_attention_weights(model, inputs)
        
        # Step 4: Create visualizations
        plot_basic_attention(attentions)
        plot_enhanced_attention(attentions, tokens)
        plot_multiple_attentions(attentions, tokens)
        
        print("\n✅ All visualizations completed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Troubleshooting tips:")
        print("   - Check your internet connection (first run downloads BERT model)")
        print("   - Verify all packages are installed correctly")
        print("   - Make sure you're using Python 3.6+")

# Run the main function
if __name__ == "__main__":
    main()