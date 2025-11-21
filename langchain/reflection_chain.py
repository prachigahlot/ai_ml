import os
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain.chains import SequentialChain
from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain

print("🔄 Starting Reflection Chain...")

# Load environment variables
load_dotenv()

# Check if API key is loaded
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("❌ ERROR: No OpenAI API key found!")
    exit(1)

# Initialize our AI model
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3
)

print("✅ AI model initialized")

# Step 1 — Generate initial answer
print("📝 Creating answer chain...")
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI tutor. Answer the question clearly and factually in about 100 words."),
    ("human", "{question}")
])

# Step 2 — Model critiques its own answer
print("🔍 Creating critique chain...")
critique_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a rigorous academic reviewer. Critique the provided answer. Identify any flaws, gaps, biases, or inaccuracies. Be constructive but thorough."),
    ("human", "Answer to critique: {answer}")
])

# Step 3 — Final improved answer
print("✨ Creating improvement chain...")
improve_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert editor. Improve the original answer based on the critique provided. Address all issues mentioned and create a comprehensive, accurate final answer."),
    ("human", "Original Answer: {answer}\n\nCritique: {critique}\n\nNow create an improved version:")
])

# Create individual chains
print("🔗 Building individual chains...")
answer_chain = LLMChain(llm=llm, prompt=answer_prompt, output_key="answer")
critique_chain = LLMChain(llm=llm, prompt=critique_prompt, output_key="critique")
improve_chain = LLMChain(llm=llm, prompt=improve_prompt, output_key="final")

print("✅ Individual chains created")

# Connect all chains together
print("🔗 Connecting chains sequentially...")
overall_chain = SequentialChain(
    chains=[answer_chain, critique_chain, improve_chain],
    input_variables=["question"],
    output_variables=["answer", "critique", "final"],
    verbose=True  # This will show step-by-step progress
)

print("✅ Sequential chain created successfully!")

# Test with a question
test_question = "Explain how transformers work in AI and machine learning."

print(f"\n🧪 TESTING WITH QUESTION: '{test_question}'")
print("=" * 70)

# Run the complete pipeline
result = overall_chain({"question": test_question})

print("\n" + "=" * 70)
print("🎉 REFLECTION PROCESS COMPLETE!")
print("=" * 70)

print("\n📖 INITIAL ANSWER:")
print("-" * 50)
print(result["answer"])

print("\n🔍 SELF-CRITIQUE:")
print("-" * 50)
print(result["critique"])

print("\n✅ FINAL IMPROVED ANSWER:")
print("-" * 50)
print(result["final"])

print(f"\n📊 PROCESS SUMMARY:")
print(f"• Initial answer length: {len(result['answer'])} characters")
print(f"• Critique length: {len(result['critique'])} characters") 
print(f"• Final answer length: {len(result['final'])} characters")
print(f"✅ Reflection chain completed successfully!")