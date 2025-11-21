#!/usr/bin/env python3
"""
ENHANCED GPT-2 CHATBOT
With personalities, conversation logging, and context memory
"""

from transformers import pipeline
import json
import datetime
import os

class EnhancedChatbot:
    def __init__(self):
        self.chatbot = None
        self.conversation_history = []
        self.context_window = []
        self.setup_model()
    
    def setup_model(self):
        """Initialize the GPT-2 model"""
        print("🔄 Loading enhanced GPT-2 chatbot...")
        self.chatbot = pipeline(
            "text-generation",
            model="gpt2",
            max_new_tokens=150,
            temperature=0.8,
            do_sample=True,
            pad_token_id=50256  # GPT-2 specific
        )
        print("✅ Enhanced chatbot ready!")
    
    def add_personality(self, prompt, personality="friendly"):
        """Add different personalities to the chatbot"""
        personalities = {
            "friendly": "You are a friendly, helpful assistant. Respond warmly and supportively.",
            "professional": "You are a professional assistant. Respond formally and accurately.",
            "funny": "You are a humorous assistant. Respond with wit and humor.",
            "scientific": "You are a scientific expert. Respond with precise, evidence-based information.",
            "empathetic": "You are an empathetic listener. Respond with understanding and compassion."
        }
        
        personality_prompt = personalities.get(personality, personalities["friendly"])
        return f"{personality_prompt}\n\nUser: {prompt}\nAssistant:"
    
    def ask_with_personality(self, user_input, personality="friendly"):
        """Ask question with specific personality"""
        enhanced_prompt = self.add_personality(user_input, personality)
        response = self.chatbot(enhanced_prompt)[0]['generated_text']
        
        # Extract assistant's response
        if "Assistant:" in response:
            return response.split("Assistant:")[-1].strip()
        return response
    
    def chat_with_context(self, user_input, context_length=3):
        """Chat with memory of previous conversations"""
        # Add current input to context
        self.context_window.append(f"User: {user_input}")
        
        # Keep only recent context
        if len(self.context_window) > context_length * 2:
            self.context_window = self.context_window[-(context_length * 2):]
        
        # Build prompt with context
        context_prompt = "\n".join(self.context_window) + "\nAssistant:"
        
        # Get response
        response = self.chatbot(context_prompt)[0]['generated_text']
        
        # Extract assistant's response
        if "Assistant:" in response:
            bot_response = response.split("Assistant:")[-1].strip()
        else:
            bot_response = response
        
        # Add bot response to context
        self.context_window.append(f"Assistant: {bot_response}")
        
        return bot_response
    
    def save_conversation(self, filename=None):
        """Save conversation to JSON file"""
        if not filename:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"conversation_{timestamp}.json"
        
        conversation_data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "exchanges": self.conversation_history
        }
        
        with open(filename, 'w') as f:
            json.dump(conversation_data, f, indent=2)
        
        print(f"💾 Conversation saved to {filename}")
        return filename
    
    def load_conversation(self, filename):
        """Load conversation from JSON file"""
        try:
            with open(filename, 'r') as f:
                data = json.load(f)
            
            self.conversation_history = data.get('exchanges', [])
            print(f"📂 Loaded conversation with {len(self.conversation_history)} exchanges")
            return True
        except Exception as e:
            print(f"❌ Error loading conversation: {e}")
            return False
    
    def start_enhanced_chat(self):
        """Main enhanced chat loop"""
        print("=" * 60)
        print("🎭 ENHANCED GPT-2 CHATBOT")
        print("=" * 60)
        print("Features:")
        print("• Multiple personalities")
        print("• Conversation memory")
        print("• Save/load conversations")
        print("• Context-aware responses")
        print("-" * 60)
        
        # Personality selection
        print("\nChoose a personality:")
        personalities = ["friendly", "professional", "funny", "scientific", "empathetic"]
        for i, personality in enumerate(personalities, 1):
            print(f"{i}. {personality.capitalize()}")
        
        try:
            choice = int(input("Enter number (1-5): ")) - 1
            selected_personality = personalities[choice] if 0 <= choice < len(personalities) else "friendly"
        except:
            selected_personality = "friendly"
        
        print(f"Selected: {selected_personality.capitalize()} mode")
        print("\nType 'help' for commands")
        print("-" * 60)
        
        exchange_count = 0
        
        while True:
            user_input = input("\nYou: ").strip()
            
            # Handle commands
            if user_input.lower() in ['exit', 'quit', 'bye']:
                print(f"Bot: Goodbye! We had {exchange_count} conversations.")
                save = input("Save conversation? (y/n): ").lower()
                if save == 'y':
                    self.save_conversation()
                break
            
            elif user_input.lower() == 'help':
                self.show_help()
                continue
            
            elif user_input.lower() == 'save':
                self.save_conversation()
                continue
            
            elif user_input.lower() == 'switch':
                new_personality = input("Enter new personality: ").strip().lower()
                selected_personality = new_personality if new_personality in [
                    "friendly", "professional", "funny", "scientific", "empathetic"
                ] else selected_personality
                print(f"Switched to {selected_personality} mode")
                continue
            
            elif user_input.lower() == 'clear':
                self.context_window.clear()
                print("Context cleared!")
                continue
            
            # Process user input
            if not user_input:
                continue
            
            print("Bot: Thinking...")
            
            # Choose response method
            if len(self.context_window) > 0:
                response = self.chat_with_context(user_input)
            else:
                response = self.ask_with_personality(user_input, selected_personality)
            
            print(f"Bot: {response}")
            
            # Save to history
            self.conversation_history.append({
                "user": user_input,
                "bot": response,
                "personality": selected_personality,
                "timestamp": datetime.datetime.now().isoformat()
            })
            
            exchange_count += 1
    
    def show_help(self):
        """Show available commands"""
        print("\n📋 AVAILABLE COMMANDS:")
        print("• 'exit', 'quit', 'bye' - End conversation")
        print("• 'save' - Save conversation to file")
        print("• 'switch' - Change personality")
        print("• 'clear' - Clear conversation memory")
        print("• 'help' - Show this help message")

def main():
    bot = EnhancedChatbot()
    bot.start_enhanced_chat()

if __name__ == "__main__":
    main()