import json

from app.services.groq_service import process_transcript_llm

transcript = """
Ajay: The backend development is complete.
Dheeraj: We need to integrate the API by Friday.
Aharon: I will handle the API integration.
Ajay: Testing is blocked because the database is unavailable.
Dheeraj: We have decided to continue using PostgreSQL.
"""

result = process_transcript_llm(transcript)

print(json.dumps(result, indent=2))