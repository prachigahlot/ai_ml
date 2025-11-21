import os
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain

print("🚀 Starting Simple Prompt Chain...")

# Load environment variables
load_dotenv()

# Check if API key is loaded
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("❌ ERROR: No OpenAI API key found!")
    print("Please check your .env file")
    exit(1)
else:
    print("✅ API key loaded successfully")

# Step 1: Create our template (the question format)
template = """
You are a precise academic summarizer.
Summarize the following text in 5 bullet points with correct facts only:

{text}
"""

prompt = PromptTemplate(
    input_variables=["text"],
    template=template
)

print("✅ Prompt template created")

# Step 2: Choose our AI model
model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3  # Lower temperature = more consistent results
)

print("✅ AI model initialized (GPT-4o-mini)")

# Step 3: Connect template + model into a chain
chain = LLMChain(llm=model, prompt=prompt)

print("✅ Chain created successfully")

# Step 4: Test it with sample text
sample_text = """
Neural networks are computing systems inspired by biological neural networks. 
They consist of interconnected nodes called neurons that process information. 
These networks learn from data through training processes like backpropagation. 
They're used in image recognition, natural language processing, and many AI applications. 
Deep learning uses multiple layers of neurons for complex pattern recognition.
Convolutional Neural Networks (CNNs) are specialized for image processing.
Recurrent Neural Networks (RNNs) work well with sequential data like text.
"""

print("\n📝 Processing sample text...")
print("=" * 50)

# Run the chain and print results
result = chain.run(text=sample_text)

print("\n🎯 SUMMARY RESULTS:")
print("=" * 50)
print(result)

print("\n✅ Simple chain completed successfully!")