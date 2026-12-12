from app.database import get_db
from app.services.context_retriever import retrieve_context
from app.services.groq_service import generate_answer

db = next(get_db())

try:
    query = input("Ask MeetHub: ")

    context = retrieve_context(db, query)

    print("\nRetrieved records:", len(context))

    answer = generate_answer(query, context)

    print("\nAnswer:", answer)

finally:
    db.close()
