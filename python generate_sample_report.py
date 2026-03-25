from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

response = llm.invoke([
    HumanMessage(content="""Generate a detailed, realistic but completely fictional medical lab report 
    for a fake patient named 'Rahul Sharma', age 45. 
    Include these sections:
    - Patient Information (name, age, gender, date)
    - Complete Blood Count (CBC) with some abnormal values
    - Liver Function Tests with some abnormal values  
    - Kidney Function Tests with some abnormal values
    - Lipid Profile
    - Doctor's notes and recommendations
    Format it exactly like a real Indian hospital lab report with reference ranges shown.""")
])

with open("sample_report.txt", "w", encoding="utf-8") as f:
    f.write(response.content)

print("Report generated and saved as sample_report.txt!")
print("\nPreview:")
print(response.content[:500])