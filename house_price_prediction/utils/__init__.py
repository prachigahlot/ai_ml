"""
House Price Prediction Utilities Module

This package contains utility functions for the house price prediction project.
"""

__version__ = "1.0.0"
__author__ = "ML Student"
__email__ = "student@example.com"

# Package initialization
print(f"Initializing utils package version {__version__}")

# Define what gets imported with "from utils import *"
__all__ = [
    'load_housing_data',
    'preprocess_data', 
    'evaluate_model',
    'save_model',
    'load_model',
    'explore_data'
]