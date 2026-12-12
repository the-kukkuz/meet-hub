import sys
import json
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from app.database import get_db
from app.services.context_retriever import retrieve_context

db = next(get_db())

try:
    context = retrieve_context(
        db,
        "What are the pending tasks?"
    )

    print("Retrieved records:", len(context))
    print(json.dumps(context, indent=2, default=str))

finally:
    db.close()