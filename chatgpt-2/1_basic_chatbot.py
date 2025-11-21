#!/usr/bin/env python3
"""
BASIC GPT-2 CHATBOT
A simple chatbot using Hugging Face Transformers
"""

from transformers import pipeline, set_seed
import time

def setup_chatbot():
    """
    Initialize the GPT-2 chatbot
    This downloads the model on first run (takes 2-5 minutes)
    """
    print("🔄 Loading GPT-2 model...")
    print("First time setup may take 2-5 minutes to download the model...")
    
    start_time = time.time()
    
    # Create text generation pipeline
    chatbot = pipeline(
        "text-generation",
        model="gpt2",
        max_new_tokens=100,
        temperature=0.7,  # Controls creativity: 0.0 = deterministic, 1.0 = creative
        do_sample=True
    )
    
    end_time = time.time()
    print(f"✅ Model loaded in {end_time - start_time:.2f} seconds")
    
    return chatbot

def ask_gpt2(chatbot, prompt, max_tokens=80):
    """
    Send a prompt to GPT-2 and get response
    """
    try:
        response = chatbot(prompt, max_new_tokens=max_tokens)
        return response[0]['generated_text']
    except Exception as e:
        return f"Error: {str(e)}"

def simple_chat_loop():
    """
    Main chat loop - basic version
    """
    print("=" * 60)
    print("🤖 GPT-2 BASIC CHATBOT")
    print("=" * 60)
    print("Commands: 'exit', 'quit', or 'bye' to end conversation")
    print("-" * 60)
    
    # Initialize chatbot
    chatbot = setup_chatbot()
    
    conversation_count = 0
    
    while True:
        # Get user input
        user_input = input("\nYou: ").strip()
        
        # Check exit conditions
        if user_input.lower() in ["exit", "quit", "bye"]:
            print(f"Bot: Goodbye! We had {conversation_count} exchanges. 👋")
            break
        
        # Don't process empty input
        if not user_input:
            print("Bot: Please type something!")
            continue
        
        print("Bot: Thinking...")
        
        # Create prompt for GPT-2
        prompt = f"User: {user_input}\nBot:"
        
        # Get response
        bot_response = ask_gpt2(chatbot, prompt)
        
        # Extract only the bot's part (clean up response)
        if "Bot:" in bot_response:
            bot_response = bot_response.split("Bot:")[-1].strip()
        
        print(f"Bot: {bot_response}")
        
        conversation_count += 1

def test_chatbot():
    """
    Test the chatbot with some example questions
    """
    chatbot = setup_chatbot()
    
    test_questions = [
        "Hello, who are you?",
        "What is artificial intelligence?",
        "Tell me a joke",
        "How does machine learning work?"
    ]
    
    print("\n🧪 TESTING CHATBOT WITH SAMPLE QUESTIONS")
    print("-" * 50)
    
    for question in test_questions:
        print(f"You: {question}")
        
        prompt = f"User: {question}\nBot:"
        response = ask_gpt2(chatbot, prompt)
        
        # Clean response
        if "Bot:" in response:
            response = response.split("Bot:")[-1].strip()
        
        print(f"Bot: {response}")
        print("-" * 50)
        time.sleep(1)  # Small delay between questions

if __name__ == "__main__":
    print("Choose an option:")
    print("1. Start interactive chat")
    print("2. Run quick test")
    
    choice = input("Enter 1 or 2: ").strip()
    
    if choice == "1":
        simple_chat_loop()
    else:
        test_chatbot()