"""Meeting Q&A service.

Provides functionality to answer user queries based on meeting transcript context.

Fix log
-------
Bug S  – _answer_who_query: speaker detection regex expanded to match hyphens
         and apostrophes, consistent with transcript_processor (loophole #11).
Fix QA – Non-person header filtering (e.g., 'Verified Knowledge Graph Facts'),
         accurate speaker utterance & action item resolution, and direct,
         to-the-point answers without robotic boilerplate.
"""

import re
from typing import Optional


NON_PERSON_HEADERS = {
    "verified knowledge graph facts",
    "knowledge graph facts",
    "knowledge graph",
    "facts",
    "meeting",
    "meetings",
    "meeting notes",
    "notes",
    "action item",
    "action items",
    "action",
    "actions",
    "decision",
    "decisions",
    "task",
    "tasks",
    "summary",
    "agenda",
    "evidence",
    "topic",
    "topics",
    "source",
    "sources",
    "blocker",
    "blockers",
    "discussion",
    "call",
    "session",
    "context",
    "details",
    "unresolved",
    "nlp extracted",
}


def _clean_person_name(name: str) -> Optional[str]:
    """Clean and validate an extracted person/speaker name."""
    if not name:
        return None
    cleaned = name.strip().strip("\"'.,:;")
    if not cleaned or len(cleaned) < 2 or len(cleaned) > 35:
        return None
    lower = cleaned.lower()
    if lower in NON_PERSON_HEADERS:
        return None
    if any(term in lower for term in ["knowledge graph", "action item", "fact", "summary", "meeting", "evidence"]):
        return None
    if re.match(r'^(?:http|www|\d+$)', lower):
        return None

    # Capitalize while preserving hyphens and apostrophes (e.g. Mary-Jane, O'Brien)
    parts = []
    for part in re.split(r'(\s+|-|\')', cleaned):
        if part.isalpha():
            parts.append(part.capitalize())
        else:
            parts.append(part)
    return "".join(parts).strip()


def find_relevant_chunks(
    query: str,
    context: list[str],
    max_chunks: int = 5,
) -> list[dict]:
    """Find the most relevant transcript chunks for a given query."""
    if not context:
        return []

    stop_words = {
        'what', 'when', 'where', 'who', 'whom', 'which', 'why', 'how',
        'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might',
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'about', 'into', 'through', 'during',
        'i', 'me', 'my', 'we', 'our', 'you', 'your', 'he', 'him', 'she', 'her',
        'it', 'its', 'they', 'them', 'their', 'this', 'that', 'these', 'those',
    }

    query_words = set(
        w.lower() for w in re.findall(r'\b\w+\b', query)
        if w.lower() not in stop_words and len(w) > 2
    )
    if not query_words:
        query_words = set(w.lower() for w in re.findall(r'\b\w+\b', query) if len(w) > 2)

    scored: list[dict] = []
    for i, chunk in enumerate(context):
        chunk_lower = chunk.lower()
        score = sum(chunk_lower.count(w) for w in query_words)
        if query.lower() in chunk_lower:
            score += 10
        if score > 0:
            meeting_id = f"Meeting_{i + 1}"
            if chunk.strip().startswith("Verified Knowledge Graph Facts:"):
                meeting_id = "Knowledge Graph"
            else:
                m = re.search(
                    r'(?:meeting|session|call|discussion)\s*(?:on|about|regarding)?\s*'
                    r'([A-Za-z0-9\s,.-]+)',
                    chunk, re.IGNORECASE,
                )
                if m:
                    cand = m.group(1).strip()[:50]
                    # Avoid matching date patterns like 26/10/2026 as meeting title
                    if not re.match(r'^\d{1,4}[/-]', cand):
                        meeting_id = cand
            scored.append({
                "score": score,
                "meeting": meeting_id,
                "snippet": _extract_snippet(chunk, query_words),
                "full_chunk": chunk,
            })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:max_chunks]


def _extract_snippet(chunk: str, query_words: set[str], max_length: int = 200) -> str:
    lines = [line.strip() for line in chunk.splitlines() if line.strip()]
    fact_lines = [
        l for l in lines
        if not l.lower().startswith("verified knowledge graph facts")
    ]
    if fact_lines:
        candidates = []
        for line in fact_lines:
            ev_m = re.search(r'Evidence:\s*["“](.+?)["”]', line, re.IGNORECASE)
            if ev_m:
                candidates.append(ev_m.group(1).strip())
            candidates.append(line)
        best, best_score = None, 0
        for cand in candidates:
            cand_lower = cand.lower()
            score = sum(1 for w in query_words if w in cand_lower)
            if score > best_score:
                best_score, best = score, cand
        if best:
            s = best.strip()
            return s[:max_length] + ("..." if len(s) > max_length else "")

    sentences = re.split(r'(?<=[.!?])\s+', chunk)
    best, best_score = None, 0
    for sentence in sentences:
        if sentence.lower().strip().startswith("verified knowledge graph facts"):
            continue
        score = sum(1 for w in query_words if w in sentence.lower())
        if score > best_score:
            best_score, best = score, sentence
    if best:
        s = best.strip()
        return s[:max_length] + ("..." if len(s) > max_length else "")

    clean_chunk = chunk.replace("Verified Knowledge Graph Facts:", "").strip()
    return (clean_chunk[:max_length] + "...") if len(clean_chunk) > max_length else clean_chunk


def answer_query(query: str, context: list[str]) -> dict:
    """Answer a user query based on meeting transcript context."""
    if not context:
        return {
            "answer": "The information is not available in the provided transcripts.",
            "sources": [],
        }

    relevant = find_relevant_chunks(query, context)
    if not relevant:
        return {
            "answer": "The information is not available in the provided transcripts.",
            "sources": [],
        }

    answer = _generate_answer(query, relevant, query.lower())
    sources = [{"meeting": c["meeting"], "snippet": c["snippet"]} for c in relevant]
    return {"answer": answer, "sources": sources}


def _generate_answer(query: str, chunks: list[dict], query_lower: str) -> str:
    if any(w in query_lower for w in ["who", "whom", "whose"]):
        return _answer_who_query(query, chunks)
    if any(w in query_lower for w in ["when", "what time", "what date"]):
        return _answer_when_query(query, chunks)
    if any(w in query_lower for w in ["what", "which"]):
        return _answer_what_query(query, chunks)
    if "why" in query_lower:
        return _answer_why_query(query, chunks)
    if "how" in query_lower:
        return _answer_how_query(query, chunks)
    if "where" in query_lower:
        return _answer_where_query(query, chunks)
    return _answer_general_query(query, chunks)


def _answer_who_query(query: str, chunks: list[dict]) -> str:
    """Answer 'who' questions with direct, to-the-point answers."""
    stop_words = {
        'what', 'when', 'where', 'who', 'whom', 'whose', 'which', 'why', 'how',
        'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might',
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'about', 'into', 'through', 'during',
        'i', 'me', 'my', 'we', 'our', 'you', 'your', 'he', 'him', 'she', 'her',
        'it', 'its', 'they', 'them', 'their', 'this', 'that', 'these', 'those',
    }
    query_words = set(
        w.lower() for w in re.findall(r'\b\w+\b', query)
        if w.lower() not in stop_words and len(w) > 2
    )

    action_candidates = []
    all_people = set()

    for chunk in chunks:
        text = chunk["full_chunk"]

        # 1. Look for speaker lines and evidence quotes: speaker : utterance
        for m in re.finditer(
            r'(?:^|[\r\n]|["“])\s*([a-zA-Z][a-zA-Z0-9\s\.\-\']{1,35}?)\s*:\s*([^"\r\n]+)',
            text, re.MULTILINE
        ):
            spk_raw, utt = m.group(1), m.group(2).strip()
            spk = _clean_person_name(spk_raw)
            if not spk:
                continue
            all_people.add(spk)

            # Score utterance against query words
            utt_lower = utt.lower()
            match_score = sum(1 for w in query_words if w in utt_lower)
            if query_words and match_score > 0:
                stmt = None
                if re.match(r'^i\s+will\s+', utt, re.IGNORECASE):
                    stmt = f"{spk} will " + re.sub(r'^i\s+will\s+', '', utt, flags=re.IGNORECASE)
                elif re.match(r'^i\s*\'?ll\s+', utt, re.IGNORECASE):
                    stmt = f"{spk} will " + re.sub(r'^i\s*\'?ll\s+', '', utt, flags=re.IGNORECASE)
                elif re.match(r'^i\s+am\s+', utt, re.IGNORECASE):
                    stmt = f"{spk} is " + re.sub(r'^i\s+am\s+', '', utt, flags=re.IGNORECASE)
                elif re.match(r'^i\'?m\s+', utt, re.IGNORECASE):
                    stmt = f"{spk} is " + re.sub(r'^i\'?m\s+', '', utt, flags=re.IGNORECASE)
                elif re.match(r'^i\s+', utt, re.IGNORECASE):
                    stmt = f"{spk} " + re.sub(r'^i\s+', '', utt, flags=re.IGNORECASE)
                else:
                    stmt = f"{spk}: \"{utt}\""
                action_candidates.append({
                    "score": match_score + 10,
                    "person": spk,
                    "statement": stmt
                })

        # 2. Look for 3rd person actions: "Naveen will complete..."
        for m in re.finditer(
            r'([a-zA-Z][a-zA-Z0-9\s\.\-\']{1,35}?)\s+(will|shall|is\s+going\s+to|is\s+testing|agreed\s+to|plans?\s+to|is\s+responsible\s+for|has\s+to|needs?\s+to|must)\s+([^.\r\n]+)',
            text, re.IGNORECASE
        ):
            raw_p, verb, action = m.group(1), m.group(2), m.group(3).strip()
            p = _clean_person_name(raw_p)
            if not p:
                continue
            all_people.add(p)
            combined_lower = f"{verb} {action}".lower()
            match_score = sum(1 for w in query_words if w in combined_lower)
            if query_words and match_score > 0:
                action_candidates.append({
                    "score": match_score + 8,
                    "person": p,
                    "statement": f"{p} {verb} {action}."
                })

        # 3. Look for KG facts: e.g. "Bob (PERSON) RESOLVES Test the login flow (TASK)"
        for m in re.finditer(
            r'([a-zA-Z][a-zA-Z0-9\s\.\-\']{1,35}?)\s*\(PERSON\)\s*([A-Z_]+)\s*([^(\r\n]+)',
            text
        ):
            raw_p, rel, target = m.group(1), m.group(2), m.group(3).strip()
            p = _clean_person_name(raw_p)
            if p:
                all_people.add(p)
                match_score = sum(1 for w in query_words if w in target.lower())
                if query_words and match_score > 0:
                    action_candidates.append({
                        "score": match_score + 7,
                        "person": p,
                        "statement": f"{p} is responsible for {target.strip()}."
                    })

        # 4. Look for structured Assignee/Owner fields
        for m in re.finditer(
            r'(?:assignee|owner|assigned\s+to|responsible)\s*[:=]\s*([a-zA-Z][a-zA-Z0-9\s\.\-\']{1,35})',
            text, re.IGNORECASE
        ):
            raw_p = m.group(1).strip()
            p = _clean_person_name(raw_p)
            if p:
                all_people.add(p)
                # Check surrounding line for query words
                match_score = sum(1 for w in query_words if w in text.lower())
                if query_words and match_score > 0:
                    action_candidates.append({
                        "score": match_score + 6,
                        "person": p,
                        "statement": f"{p} is assigned to this task."
                    })

    if action_candidates:
        action_candidates.sort(key=lambda x: x["score"], reverse=True)
        best = action_candidates[0]
        stmt = best["statement"].strip()
        if not stmt.endswith("."):
            stmt += "."
        return stmt

    if all_people:
        return f"{', '.join(sorted(all_people)[:5])}."

    return "No specific individuals are mentioned in relation to this query."


def _answer_when_query(query: str, chunks: list[dict]) -> str:
    stop_words = {
        'what', 'when', 'where', 'who', 'which', 'why', 'how', 'is', 'are', 'was',
        'were', 'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'
    }
    query_words = set(
        w.lower() for w in re.findall(r'\b\w+\b', query)
        if w.lower() not in stop_words and len(w) > 2
    )

    date_pattern = (
        r'\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{4}|'
        r'(?:January|February|March|April|May|June|July|August|'
        r'September|October|November|December)\s+\d{1,2},?\s+\d{4}|'
        r'\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)|'
        r'(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}|'
        r'(?:morning|afternoon|evening|night|noon|midnight|\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)))\b'
    )

    best_candidate = None
    best_score = 0

    for chunk in chunks:
        lines = re.split(r'[\r\n.]+', chunk["full_chunk"])
        for line in lines:
            line_str = line.strip()
            if not line_str or line_str.lower().startswith("verified knowledge graph facts"):
                continue
            dates_found = re.findall(date_pattern, line_str, re.IGNORECASE)
            if dates_found:
                score = sum(1 for w in query_words if w in line_str.lower())
                if score > best_score:
                    best_score = score
                    prep_m = re.search(r'\b(by|before|on|at|until)\s+(' + date_pattern + r')', line_str, re.IGNORECASE)
                    if prep_m:
                        best_candidate = f"{prep_m.group(1).capitalize()} {prep_m.group(2)}"
                    else:
                        best_candidate = dates_found[0]

    if best_candidate and best_score > 0:
        return f"{best_candidate}."

    dates: list[str] = []
    for chunk in chunks:
        dates += re.findall(date_pattern, chunk["full_chunk"], re.IGNORECASE)

    if dates:
        unique = []
        for d in dates:
            d_clean = d.strip()
            if d_clean and d_clean not in unique:
                unique.append(d_clean)
        return f"{', '.join(unique[:3])}."

    return "No specific dates or times are mentioned in relation to this query."


def _answer_what_query(query: str, chunks: list[dict]) -> str:
    stop_words = {
        'what', 'which', 'is', 'are', 'was', 'were', 'the', 'a', 'an', 'in', 'on',
        'at', 'to', 'for', 'of', 'with', 'by'
    }
    query_words = set(
        w.lower() for w in re.findall(r'\b\w+\b', query)
        if w.lower() not in stop_words and len(w) > 2
    )

    answers: list[str] = []
    for chunk in chunks:
        matches = re.findall(
            r'(?:decided|agreed|will|resolution|decision\s+is|action\s+item)'
            r'[:\s]+([^.\n]+)',
            chunk["full_chunk"], re.IGNORECASE,
        )
        answers.extend(m.strip() for m in matches if m.strip())

    if answers:
        if query_words:
            scored = sorted(answers, key=lambda a: sum(1 for w in query_words if w in a.lower()), reverse=True)
            res = scored[0]
        else:
            res = answers[0]
        res = re.sub(r'^(?:to|that)\s+', '', res.strip(), flags=re.IGNORECASE)
        if res:
            res = res[0].upper() + res[1:]
        return res if res.endswith(".") else f"{res}."

    if chunks:
        snippet = chunks[0]["snippet"].strip()
        if snippet.lower().startswith("verified knowledge graph facts:"):
            snippet = snippet.split(":", 1)[-1].strip()
        return snippet if snippet.endswith(".") else f"{snippet}."

    return "The information is not available."


def _answer_why_query(query: str, chunks: list[dict]) -> str:
    reasons: list[str] = []
    for chunk in chunks:
        matches = re.findall(
            r'(?:because|since|therefore|thus|hence|due\s+to|as\s+a\s+result)[^.\n]+',
            chunk["full_chunk"], re.IGNORECASE,
        )
        reasons.extend(m.strip() for m in matches if m.strip())

    if reasons:
        ans = reasons[0].strip()
        ans = ans[0].upper() + ans[1:]
        return ans if ans.endswith(".") else f"{ans}."

    if chunks:
        snippet = chunks[0]["snippet"].strip()
        return snippet if snippet.endswith(".") else f"{snippet}."

    return "The information is not available."


def _answer_how_query(query: str, chunks: list[dict]) -> str:
    processes: list[str] = []
    for chunk in chunks:
        matches = re.findall(
            r'(?:by|through|using|via|method|process|steps?)[^.\n]+',
            chunk["full_chunk"], re.IGNORECASE,
        )
        processes.extend(m.strip() for m in matches if m.strip())

    if processes:
        ans = processes[0].strip()
        ans = ans[0].upper() + ans[1:]
        return ans if ans.endswith(".") else f"{ans}."

    if chunks:
        snippet = chunks[0]["snippet"].strip()
        return snippet if snippet.endswith(".") else f"{snippet}."

    return "The information is not available."


def _answer_where_query(query: str, chunks: list[dict]) -> str:
    locations: list[str] = []
    for chunk in chunks:
        matches = re.findall(
            r'(?:at|in|location|place|room|building|office|conference)[^.\n]+',
            chunk["full_chunk"], re.IGNORECASE,
        )
        locations.extend(m.strip() for m in matches if m.strip())

    if locations:
        ans = locations[0].strip()
        ans = ans[0].upper() + ans[1:]
        return ans if ans.endswith(".") else f"{ans}."

    if chunks:
        snippet = chunks[0]["snippet"].strip()
        return snippet if snippet.endswith(".") else f"{snippet}."

    return "The information is not available."


def _answer_general_query(query: str, chunks: list[dict]) -> str:
    if not chunks:
        return "The information is not available in the provided transcripts."
    snippet = chunks[0]["snippet"].strip()
    if snippet.lower().startswith("verified knowledge graph facts:"):
        snippet = snippet.split(":", 1)[-1].strip()
    return snippet if snippet.endswith(".") else f"{snippet}."
