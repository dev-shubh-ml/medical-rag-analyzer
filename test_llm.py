from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    max_output_tokens=200,   # ✅ hard cap on response size
    temperature=0.3          # ✅ avoids unnecessary long outputs
)

response = llm.invoke([
    SystemMessage(content="You are a helpful medical assistant."),
    HumanMessage(content="What does a high creatinine level indicate?")
])

print(response.content)