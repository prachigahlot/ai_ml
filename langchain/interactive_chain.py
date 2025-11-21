import os
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain

def setup_environment():
    """Setup and verify environment"""
    print("🔧 Setting up environment...")
    load_dotenv()
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ ERROR: No OpenAI API key found in .env file!")
        print("Please make sure you have:")
        print("1. Created a .env file")
        print("2. Added: OPENAI_API_KEY=your_actual_key_here")
        return None
    
    print("✅ Environment setup complete")
    return api_key

def create_summarizer_chain():
    """Create the summarizer chain"""
    print("📝 Creating summarizer chain...")
    
    template = """
    You are a helpful AI assistant. Please summarize the following text clearly and concisely.
    
    TEXT TO SUMMARIZE:
    {text}
    
    Please provide:
    1. A brief overview (2-3 sentences)
    2. 3-5 key points as bullet points
    3. One practical application or example
    
    SUMMARY:
    """
    
    prompt = PromptTemplate(
        input_variables=["text"],
        template=template
    )
    
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    chain = LLMChain(llm=model, prompt=prompt)
    
    print("✅ Summarizer chain ready!")
    return chain

def main():
    """Main interactive function"""
    print("=" * 60)
    print("🤖 LANGCHAIN INTERACTIVE SUMMARIZER")
    print("=" * 60)
    
    # Setup
    api_key = setup_environment()
    if not api_key:
        return
    
    # Create chain
    chain = create_summarizer_chain()
    
    print("\n💡 How to use:")
    print("• Enter text you want to summarize")
    print("• Type 'quit' to exit")
    print("• Type 'sample' to use sample text")
    print("-" * 50)
    
    while True:
        print("\n📥 Enter your text (or 'quit'/'sample'):")
        user_input = input("> ")
        
        if user_input.lower() == 'quit':
            print("👋 Thanks for using LangChain Summarizer!")
            break
            
        elif user_input.lower() == 'sample':
            # Use sample text
            sample_text = """
            Artificial Intelligence (AI) refers to the simulation of human intelligence in machines. 
            Machine Learning is a subset of AI that enables computers to learn without explicit programming. 
            Deep Learning uses neural networks with multiple layers. Natural Language Processing (NLP) allows 
            computers to understand human language. Computer Vision enables machines to interpret visual information.
            AI is used in healthcare for disease detection, in finance for fraud detection, and in 
            self-driving cars for navigation and decision-making.
            """
            print("🔤 Using sample text about AI...")
            text_to_process = sample_text
            
        elif user_input.strip() == "":
            print("⚠️  Please enter some text or a command")
            continue
            
        else:
            text_to_process = user_input
        
        # Process the text
        print("\n⏳ Processing... This may take a few seconds.")
        try:
            result = chain.run(text=text_to_process)
            print("\n" + "=" * 50)
            print("📊 SUMMARY RESULT:")
            print("=" * 50)
            print(result)
            print("=" * 50)
            
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Please check your API key and internet connection")

if __name__ == "__main__":
    main()