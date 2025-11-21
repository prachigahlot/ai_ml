"""
Utility functions for neural network training
"""

import numpy as np
import matplotlib.pyplot as plt

def calculate_parameters(input_neurons, hidden_neurons, output_neurons):
    """
    Calculate total parameters in a neural network
    """
    hidden_params = (input_neurons * hidden_neurons) + hidden_neurons
    output_params = (hidden_neurons * output_neurons) + output_neurons
    total_params = hidden_params + output_params
    
    print(f"Hidden layer: ({input_neurons} inputs × {hidden_neurons} neurons) + {hidden_neurons} biases = {hidden_params}")
    print(f"Output layer: ({hidden_neurons} inputs × {output_neurons} neurons) + {output_neurons} biases = {output_params}")
    print(f"Total parameters: {total_params}")
    
    return total_params

def explain_activations():
    """
    Print explanation of activation functions
    """
    print("\n" + "="*40)
    print("ACTIVATION FUNCTIONS EXPLAINED")
    print("="*40)
    print("ReLU: f(x) = max(0, x)")
    print("     - Fast learning, prevents vanishing gradient")
    print("     - Output range: [0, ∞)")
    print()
    print("Tanh: f(x) = (e^x - e^-x)/(e^x + e^-x)")
    print("     - Smooth, zero-centered")
    print("     - Output range: [-1, 1]")
    print()
    print("Sigmoid: f(x) = 1/(1 + e^-x)")
    print("     - Good for probabilities")
    print("     - Output range: [0, 1]")