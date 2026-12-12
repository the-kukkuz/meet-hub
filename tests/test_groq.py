import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv(override=True)

client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com"
)

response = client.chat.completions.create(
    model=os.getenv("GROQ_MODEL"),
    messages=[
        {
            "role": "user",
            "content": "Reply with: Groq connection successful."
        }
    ]
)

print(response.choices[0].message.content)