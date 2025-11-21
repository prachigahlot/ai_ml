#!/usr/bin/env python3
"""
Installation script for GPT-2 Chatbot dependencies
Run this first!
"""

import subprocess
import sys

def install_packages():
    packages = ['transformers', 'torch', 'numpy']
    
    print("🚀 Installing dependencies...")
    print("This may take a few minutes for the first time.")
    print("Downloading GPT-2 model (about 500MB)...")
    
    for package in packages:
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
            print(f"✅ {package} installed successfully")
        except subprocess.CalledProcessError:
            print(f"❌ Failed to install {package}")
    
    print("\n🎉 All dependencies installed!")
    print("Now you can run the chatbot scripts.")

if __name__ == "__main__":
    install_packages()