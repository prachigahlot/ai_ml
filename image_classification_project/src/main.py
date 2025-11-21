#!/usr/bin/env python3
"""
Main script to run the Deep Learning project
"""

import argparse
import torch
from train import train_mnist_model
from utils import count_parameters

def main():
    parser = argparse.ArgumentParser(description='Deep Learning MNIST Project')
    parser.add_argument('--model', type=str, default='simple', 
                       choices=['simple', 'improved'],
                       help='Model architecture to use')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("DEEP LEARNING MNIST PROJECT")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print("=" * 60)
    
    # Train the model
    trainer, model = train_mnist_model(
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )
    
    print("\nTraining completed!")
    print(f"Final model has {count_parameters(model):,} parameters")
    
    # Save model
    torch.save(model.state_dict(), f'../models/mnist_{args.model}_model.pth')
    print(f"Model saved to models/mnist_{args.model}_model.pth")

if __name__ == "__main__":
    main()