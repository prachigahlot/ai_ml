#!/usr/bin/env python3
"""
LEARNING GPT-2 CHATBOT
Chatbot that learns from corrections and remembers feedback
"""

from transformers import pipeline
import json
import os
import re
from datetime import datetime

class LearningChatbot:
    def __init__(self):
        self.chatbot = None
        self.beliefs = {}  # Stores corrected responses
        self.conversation_history = []
        self.learning_data_file = "learning_data.json"
        self.correction_count = 0
        self.setup_model()
        self.load_learning_data()
    
    def setup_model(self):
        """Initialize GPT-2 model"""
        print("🧠 Loading Learning Chatbot...")
        self.chatbot = pipeline(
            "text-generation",
            model="gpt2",
            max_new_tokens=120,
            temperature=0.7,
            do_sample=True
        )
        print("✅ Learning chatbot ready!")
    
    def load_learning_data(self):
        """Load previously learned beliefs"""
        try:
            if os.path.exists(self.learning_data_file):
                with open(self.learning_data_file, 'r') as f:
                    data = json.load(f)
                    self.beliefs = data.get('beliefs', {})
                    self.correction_count = data.get('correction_count', 0)
                print(f"📚 Loaded {len(self.beliefs)} beliefs and {self.correction_count} corrections")
        except Exception as e:
            print(f"❌ Error loading learning data: {e}")
    
    def save_learning_data(self):
        """Save learned beliefs to file"""
        try:
            data = {
                'beliefs': self.beliefs,
                'correction_count': self.correction_count,
                'last_updated': datetime.now().isoformat()
            }
            with open(self.learning_data_file, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"💾 Saved {len(self.beliefs)} beliefs to {self.learning_data_file}")
        except Exception as e:
            print(f"❌ Error saving learning data: {e}")
    
    def find_similar_belief(self, user_input):
        """Find if we have a learned response for similar input"""
        user_words = set(re.findall(r'\w+', user_input.lower()))
        
        for stored_input, belief_data in self.beliefs.items():
            if belief_data.get('feedback') != 'positive':
                continue
            
            stored_words = set(re.findall(r'\w+', stored_input.lower()))
            
            # Calculate similarity
            common_words = user_words.intersection(stored_words)
            if len(common_words) >= 2:  # At least 2 common words
                similarity = len(common_words) / len(user_words.union(stored_words))
                if similarity > 0.3:  # 30% similarity threshold
                    return stored_input, belief_data
        
        return None, None
    
    def get_ai_response(self, user_input):
        """Get response from GPT-2"""
        prompt = f"User: {user_input}\nAssistant:"
        response = self.chatbot(prompt)[0]['generated_text']
        
        if "Assistant:" in response:
            return response.split("Assistant:")[-1].strip()
        return response
    
    def handle_correction(self, user_input, wrong_response):
        """Process user correction and update beliefs"""
        print("🤔 I see I made a mistake. Please help me learn!")
        correct_response = input("What should I have said instead? ").strip()
        
        if correct_response:
            # Store the correction
            self.beliefs[user_input] = {
                'wrong_response': wrong_response,
                'correct_response': correct_response,
                'feedback': 'positive',
                'learned_at': datetime.now().isoformat(),
                'used_count': 0
            }
            self.correction_count += 1
            
            print("✅ Thank you! I've learned from this correction.")
            print(f"📝 I'll remember to say: '{correct_response}'")
            print(f"🎯 Total corrections learned: {self.correction_count}")
            
            # Save learning data
            self.save_learning_data()
        else:
            print("❌ No correction provided. I'll try to do better next time!")
    
    def get_response(self, user_input):
        """Get response, using learned beliefs when available"""
        # Check for similar learned beliefs first
        similar_input, belief_data = self.find_similar_belief(user_input)
        
        if similar_input and belief_data:
            print(f"🔍 Using learned response for similar question...")
            belief_data['used_count'] = belief_data.get('used_count', 0) + 1
            return belief_data['correct_response']
        
        # Otherwise, use GPT-2
        return self.get_ai_response(user_input)
    
    def start_learning_chat(self):
        """Main learning chat loop"""
        print("=" * 60)
        print("🧠 LEARNING GPT-2 CHATBOT")
        print("=" * 60)
        print("I learn from corrections! If I say something wrong,")
        print("type 'correction' or 'that's wrong' and teach me the right answer.")
        print("-" * 60)
        print("Commands: 'exit', 'stats', 'beliefs', 'help'")
        print("-" * 60)
        
        conversation_count = 0
        
        while True:
            user_input = input("\nYou: ").strip()
            
            # Handle commands
            if user_input.lower() in ['exit', 'quit']:
                print(f"Bot: Goodbye! We had {conversation_count} conversations.")
                self.save_learning_data()
                break
            
            elif user_input.lower() == 'stats':
                self.show_stats()
                continue
            
            elif user_input.lower() == 'beliefs':
                self.show_beliefs()
                continue
            
            elif user_input.lower() == 'help':
                self.show_help()
                continue
            
            elif user_input.lower() in ['correction', 'that\'s wrong', 'wrong']:
                if self.conversation_history:
                    last_exchange = self.conversation_history[-1]
                    self.handle_correction(
                        last_exchange['user_input'],
                        last_exchange['bot_response']
                    )
                else:
                    print("Bot: I'm not sure what I said wrong. Can you be more specific?")
                continue
            
            # Process normal input
            if not user_input:
                continue
            
            print("Bot: Thinking...")
            bot_response = self.get_response(user_input)
            print(f"Bot: {bot_response}")
            
            # Save to history
            self.conversation_history.append({
                'user_input': user_input,
                'bot_response': bot_response,
                'timestamp': datetime.now().isoformat()
            })
            
            conversation_count += 1
            
            # Ask for feedback occasionally
            if conversation_count % 5 == 0 and len(self.conversation_history) > 0:
                self.ask_for_feedback()
    
    def ask_for_feedback(self):
        """Occasionally ask for feedback on responses"""
        print("\n--- Feedback Time ---")
        print("How was my last response?")
        print("1. 👍 Good")
        print("2. 👎 Could be better")
        print("3. 🤔 Skip")
        
        choice = input("Enter 1, 2, or 3: ").strip()
        
        if choice == "2" and self.conversation_history:
            last_exchange = self.conversation_history[-1]
            self.handle_correction(
                last_exchange['user_input'],
                last_exchange['bot_response']
            )
        elif choice == "1":
            print("✅ Thanks for the positive feedback!")
    
    def show_stats(self):
        """Show learning statistics"""
        print("\n📊 LEARNING STATISTICS:")
        print(f"Total conversations: {len(self.conversation_history)}")
        print(f"Corrections learned: {self.correction_count}")
        print(f"Beliefs stored: {len(self.beliefs)}")
        
        positive_beliefs = [b for b in self.beliefs.values() if b.get('feedback') == 'positive']
        print(f"Positive beliefs: {len(positive_beliefs)}")
        
        if positive_beliefs:
            most_used = max(positive_beliefs, key=lambda x: x.get('used_count', 0))
            print(f"Most used belief: used {most_used.get('used_count', 0)} times")
    
    def show_beliefs(self):
        """Show all learned beliefs"""
        print("\n📚 LEARNED BELIEFS:")
        
        positive_beliefs = {k: v for k, v in self.beliefs.items() 
                           if v.get('feedback') == 'positive'}
        
        if not positive_beliefs:
            print("No beliefs learned yet. Correct me when I'm wrong!")
            return
        
        for i, (user_input, data) in enumerate(positive_beliefs.items(), 1):
            print(f"\n{i}. When you ask: '{user_input}'")
            print(f"   I learned to say: '{data['correct_response']}'")
            print(f"   Used: {data.get('used_count', 0)} times")
    
    def show_help(self):
        """Show available commands"""
        print("\n📋 LEARNING CHATBOT COMMANDS:")
        print("• 'exit', 'quit' - End conversation")
        print("• 'correction', 'that's wrong' - Correct my last response")
        print("• 'stats' - Show learning statistics")
        print("• 'beliefs' - Show all learned beliefs")
        print("• 'help' - Show this help message")

def main():
    bot = LearningChatbot()
    bot.start_learning_chat()

if __name__ == "__main__":
    main()