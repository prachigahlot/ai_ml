#!/usr/bin/env python3
"""
ATTENTION MECHANISM DEEP DIVE
This script specifically analyzes how BERT's attention mechanism works.
It shows how the model "pays attention" to different words when processing text.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoModel, AutoTokenizer
import seaborn as sns

class AttentionAnalyzer:
    def __init__(self, model_name="bert-base-uncased"):
        """
        Initialize the attention analyzer
        
        Args:
            model_name: Which BERT model to use
        """
        print("🔧 Initializing Attention Analyzer...")
        
        # Load tokenizer - converts text to numbers
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load model with attention outputs enabled
        self.model = AutoModel.from_pretrained(
            model_name,
            output_attentions=True,  # This is crucial - makes model return attention weights
            output_hidden_states=True
        )
        
        # Set model to evaluation mode (no training)
        self.model.eval()
        
        print("✅ Model and tokenizer loaded successfully!")
        print(f"Model: {model_name}")
        print(f"Layers: {len(self.model.encoder.layer)}")
        print(f"Attention heads per layer: {self.model.config.num_attention_heads}")

    def tokenize_text(self, text):
        """
        Convert text into tokens and token IDs that BERT understands
        
        Args:
            text: Input sentence to analyze
            
        Returns:
            tokens: Human-readable tokens
            inputs: Model-ready input tensors
        """
        print(f"\n📝 Tokenizing: '{text}'")
        
        # Tokenize the text
        inputs = self.tokenizer(text, return_tensors="pt")
        
        # Convert token IDs back to readable tokens
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        print("Tokenization results:")
        print(f"  Original text: {text}")
        print(f"  Tokens: {tokens}")
        print(f"  Token IDs: {inputs['input_ids'].tolist()[0]}")
        print(f"  Special tokens: [CLS] = start, [SEP] = end, ## = subword")
        
        return tokens, inputs

    def get_attention_weights(self, inputs):
        """
        Run the model and extract attention weights
        
        Args:
            inputs: Tokenized input from tokenizer
            
        Returns:
            attentions: All attention weights from all layers and heads
        """
        print("\n🧠 Running model to get attention weights...")
        
        # Disable gradient calculation for inference (faster, less memory)
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # attentions is a tuple with 12 elements (one per layer)
        # Each element shape: [batch_size, num_heads, sequence_length, sequence_length]
        attentions = outputs.attentions
        
        print(f"📊 Attention weights extracted:")
        print(f"  Number of layers: {len(attentions)}")
        print(f"  Number of attention heads: {attentions[0].shape[1]}")
        print(f"  Sequence length: {attentions[0].shape[2]}")
        print(f"  Attention matrix shape per head: {attentions[0].shape[2:]}")
        
        return attentions

    def visualize_layer_attention(self, attentions, tokens, layer_num=0, save_path=None):
        """
        Create a comprehensive visualization for one specific layer
        
        Args:
            attentions: All attention weights
            tokens: Token list for labeling
            layer_num: Which layer to visualize (0-11 for BERT-base)
            save_path: Where to save the visualization
        """
        print(f"\n📈 Visualizing Layer {layer_num} Attention")
        
        # Get attention weights for the specified layer
        # Shape: [batch_size=1, num_heads=12, seq_len, seq_len]
        layer_attention = attentions[layer_num][0]  # Remove batch dimension
        
        # Create figure with subplots
        num_heads = layer_attention.shape[0]
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        fig.suptitle(
            f'BERT Attention Weights - Layer {layer_num}\n'
            f'Rows: "from" token, Columns: "to" token', 
            fontsize=16, 
            y=0.95
        )
        
        # Plot each attention head
        for head in range(num_heads):
            row, col = head // 4, head % 4
            ax = axes[row, col]
            
            # Get attention weights for this head and convert to numpy
            attention_weights = layer_attention[head].detach().numpy()
            
            # Create heatmap
            im = ax.imshow(attention_weights, cmap='viridis', aspect='auto', vmin=0, vmax=1)
            
            # Set labels and title
            ax.set_xticks(range(len(tokens)))
            ax.set_yticks(range(len(tokens)))
            ax.set_xticklabels(tokens, rotation=45, fontsize=8)
            ax.set_yticklabels(tokens, fontsize=8)
            ax.set_title(f'Head {head}', fontweight='bold')
            
            # Add values to cells for small matrices
            if len(tokens) <= 8:
                for i in range(len(tokens)):
                    for j in range(len(tokens)):
                        ax.text(j, i, f'{attention_weights[i, j]:.2f}',
                               ha="center", va="center", color="white", fontsize=6)
        
        # Add colorbar
        plt.tight_layout()
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(im, cax=cbar_ax)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Visualization saved to: {save_path}")
        
        plt.show()

    def analyze_attention_patterns(self, attentions, tokens, specific_tokens=None):
        """
        Analyze specific attention patterns and relationships
        
        Args:
            attentions: All attention weights
            tokens: Token list
            specific_tokens: Which tokens to analyze specifically
        """
        print("\n🔍 Analyzing Attention Patterns")
        
        if specific_tokens is None:
            specific_tokens = ['[CLS]', 'identity', 'dynamic']
        
        # Analyze layer 0 (early, syntactic patterns) and layer 11 (late, semantic patterns)
        for layer_num in [0, 11]:
            print(f"\n📋 Layer {layer_num} Analysis:")
            layer_attention = attentions[layer_num][0]  # Remove batch dimension
            
            for token in specific_tokens:
                if token in tokens:
                    token_idx = tokens.index(token)
                    self._analyze_token_attention(layer_attention, tokens, token_idx, token, layer_num)

    def _analyze_token_attention(self, layer_attention, tokens, token_idx, token_name, layer_num):
        """Analyze attention for a specific token"""
        print(f"\n  Token: '{token_name}' (position {token_idx})")
        
        # Get attention from this token to all other tokens (average across heads)
        attention_from_token = layer_attention[:, token_idx, :].mean(dim=0)  # Average over heads
        attention_from_token = attention_from_token.detach().numpy()
        
        # Get attention to this token from all other tokens
        attention_to_token = layer_attention[:, :, token_idx].mean(dim=0)  # Average over heads
        attention_to_token = attention_to_token.detach().numpy()
        
        # Find top 3 tokens this token attends TO
        print(f"    Top tokens '{token_name}' pays attention TO:")
        from_scores = [(tokens[i], attention_from_token[i]) for i in range(len(tokens))]
        from_scores.sort(key=lambda x: x[1], reverse=True)
        for i, (token, score) in enumerate(from_scores[:3]):
            print(f"      {i+1}. {token}: {score:.4f}")
        
        # Find top 3 tokens that attend TO this token
        print(f"    Top tokens that pay attention TO '{token_name}':")
        to_scores = [(tokens[i], attention_to_token[i]) for i in range(len(tokens))]
        to_scores.sort(key=lambda x: x[1], reverse=True)
        for i, (token, score) in enumerate(to_scores[:3]):
            print(f"      {i+1}. {token}: {score:.4f}")

    def compare_sentences(self, sentences):
        """
        Compare attention patterns across different sentences
        
        Args:
            sentences: List of sentences to compare
        """
        print("\n" + "="*60)
        print("🔄 COMPARING ATTENTION ACROSS SENTENCES")
        print("="*60)
        
        for i, sentence in enumerate(sentences):
            print(f"\n{i+1}. Analyzing: '{sentence}'")
            
            # Tokenize and get attention
            tokens, inputs = self.tokenize_text(sentence)
            attentions = self.get_attention_weights(inputs)
            
            # Analyze overall attention patterns
            layer_0_attention = attentions[0][0].mean(dim=0)  # Average over heads in layer 0
            layer_11_attention = attentions[11][0].mean(dim=0)  # Average over heads in layer 11
            
            print(f"   Layer 0 - Self-attention strength: {layer_0_attention.diag().mean():.4f}")
            print(f"   Layer 11 - Self-attention strength: {layer_11_attention.diag().mean():.4f}")
            
            # Show cross-attention between content words
            content_tokens = [t for t in tokens if t not in ['[CLS]', '[SEP]'] and not t.startswith('##')]
            if len(content_tokens) >= 2:
                idx1 = tokens.index(content_tokens[0])
                idx2 = tokens.index(content_tokens[1])
                cross_attention = layer_11_attention[idx1, idx2]
                print(f"   Cross-attention '{content_tokens[0]}' → '{content_tokens[1]}': {cross_attention:.4f}")

    def create_attention_summary(self, attentions, tokens):
        """
        Create a summary of attention across all layers
        
        Args:
            attentions: All attention weights
            tokens: Token list
        """
        print("\n" + "="*60)
        print("📊 ATTENTION SUMMARY ACROSS ALL LAYERS")
        print("="*60)
        
        num_layers = len(attentions)
        num_heads = attentions[0].shape[1]
        
        # Create summary statistics
        print(f"\n📈 Summary Statistics:")
        print(f"Total layers: {num_layers}")
        print(f"Heads per layer: {num_heads}")
        print(f"Total attention heads: {num_layers * num_heads}")
        print(f"Sequence length: {len(tokens)}")
        
        # Analyze attention patterns by layer
        print(f"\n🔬 Layer-by-Layer Analysis:")
        for layer in range(num_layers):
            layer_att = attentions[layer][0]  # Remove batch dimension
            
            # Calculate statistics
            self_attention_strength = layer_att.diagonal(dim1=1, dim2=2).mean().item()
            cross_attention_strength = (layer_att.sum(dim=(1,2)) - layer_att.diagonal(dim1=1, dim2=2).sum(dim=1)).mean().item()
            
            print(f"  Layer {layer:2d}:")
            print(f"    Self-attention: {self_attention_strength:.4f}")
            print(f"    Cross-attention: {cross_attention_strength:.4f}")

def main():
    """Main function to demonstrate attention analysis"""
    
    # Initialize analyzer
    analyzer = AttentionAnalyzer()
    
    # Sample sentences for analysis
    sentences = [
        "Identity is dynamic",
        "The cat sat on the mat",
        "Artificial intelligence understands language",
        "Love conquers all things"
    ]
    
    # Analyze each sentence
    for sentence in sentences:
        print("\n" + "="*80)
        print(f"ANALYZING: '{sentence}'")
        print("="*80)
        
        # Step 1: Tokenize
        tokens, inputs = analyzer.tokenize_text(sentence)
        
        # Step 2: Get attention weights
        attentions = analyzer.get_attention_weights(inputs)
        
        # Step 3: Visualize specific layers
        analyzer.visualize_layer_attention(attentions, tokens, layer_num=0, save_path=f"layer_0_{sentence[:10]}.png")
        analyzer.visualize_layer_attention(attentions, tokens, layer_num=11, save_path=f"layer_11_{sentence[:10]}.png")
        
        # Step 4: Analyze patterns
        analyzer.analyze_attention_patterns(attentions, tokens)
        
        # Step 5: Create summary
        analyzer.create_attention_summary(attentions, tokens)
    
    # Compare all sentences
    analyzer.compare_sentences(sentences)
    
    print("\n🎉 Attention analysis completed!")
    print("💡 Key insights:")
    print("   - Early layers (0-3) often capture syntactic relationships")
    print("   - Middle layers (4-8) capture semantic relationships") 
    print("   - Late layers (9-11) capture high-level contextual relationships")
    print("   - Different attention heads specialize in different types of relationships")

if __name__ == "__main__":
    main()