import os
from dotenv import load_dotenv

def test_environment():
    """Test if environment is properly set up"""
    print("🧪 Testing Environment Setup...")
    
    # Load environment
    load_dotenv()
    
    # Check API key
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        print(f"✅ API Key found: {api_key[:10]}...{api_key[-5:]}")
    else:
        print("❌ API Key not found!")
        return False
    
    # Check Python version
    import sys
    print(f"✅ Python version: {sys.version}")
    
    # Check installed packages
    try:
        import langchain
        print(f"✅ LangChain version: {langchain.__version__}")
    except ImportError:
        print("❌ LangChain not installed!")
        return False
        
    try:
        import openai
        print("✅ OpenAI package available")
    except ImportError:
        print("❌ OpenAI package not installed!")
        return False
    
    return True

def test_simple_chain():
    """Test the simple chain functionality"""
    print("\n🧪 Testing Simple Chain...")
    
    try:
        from simple_prompt_chain import chain
        
        test_text = "Python is a programming language known for its simplicity and readability."
        result = chain.run(text=test_text)
        
        print("✅ Simple chain test PASSED")
        print(f"📝 Result preview: {result[:100]}...")
        return True
        
    except Exception as e:
        print(f"❌ Simple chain test FAILED: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("🔧 LANGCHAIN SETUP TESTER")
    print("=" * 50)
    
    # Run tests
    env_ok = test_environment()
    
    if env_ok:
        print("\n✅ All environment tests passed!")
        print("\n🚀 You're ready to use LangChain!")
    else:
        print("\n❌ Some tests failed. Please check your setup.")
        print("\n💡 Troubleshooting tips:")
        print("1. Make sure .env file exists with OPENAI_API_KEY")
        print("2. Run: pip install langchain langchain-openai python-dotenv")
        print("3. Check your internet connection")