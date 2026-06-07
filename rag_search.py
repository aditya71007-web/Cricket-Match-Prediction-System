"""
rag_search.py — Task 3 (Bonus): Semantic Search Using Vector Embeddings
Veloria Tech ML Intern Assignment

What this script does:
  1. Loads match records from match_data.csv (or uses built-in fallback data)
  2. Converts each match into a natural-language sentence
  3. Generates vector embeddings using sentence-transformers (all-MiniLM-L6-v2)
  4. Stores vectors in-memory (simple list — no external DB required)
  5. Accepts a user query and returns the 3 most semantically similar matches

This is a lightweight RAG (Retrieval-Augmented Generation) retrieval layer.
In a full RAG pipeline, the retrieved results would be passed to an LLM for
answer generation. Here we demonstrate the retrieval step clearly.

Install:
  pip install sentence-transformers pandas numpy
  pip install chromadb   ← optional, script uses in-memory list by default
"""

import pandas as pd
import numpy as np
import sys

# ─────────────────────────────────────────────────────────────────────────────
# Try to import sentence-transformers; give a clear error if not installed
# ─────────────────────────────────────────────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False
    print("[WARN] sentence-transformers not installed.")
    print("       Run:  pip install sentence-transformers")
    print("       Falling back to simple keyword-based search for demo.\n")


# ─────────────────────────────────────────────────────────────────────────────
# FALLBACK DATA (same as scraper.py — used when CSV is missing)
# ─────────────────────────────────────────────────────────────────────────────
FALLBACK_DATA = [
    {"match_date": "2024-03-17", "team1": "India", "team2": "Australia",
     "venue": "M. Chinnaswamy Stadium, Bengaluru",
     "result": "India won by 99 runs", "top_scorer": "Virat Kohli", "top_score": 100},
    {"match_date": "2024-03-15", "team1": "India", "team2": "Australia",
     "venue": "Rajiv Gandhi International Stadium, Hyderabad",
     "result": "Australia won by 66 runs", "top_scorer": "Travis Head", "top_score": 89},
    {"match_date": "2024-03-12", "team1": "India", "team2": "Australia",
     "venue": "Vidarbha Cricket Association Stadium, Nagpur",
     "result": "India won by 5 wickets", "top_scorer": "Shubman Gill", "top_score": 104},
    {"match_date": "2023-12-03", "team1": "Australia", "team2": "India",
     "venue": "Wankhede Stadium, Mumbai",
     "result": "Australia won (World Cup Final)", "top_scorer": "Travis Head", "top_score": 137},
    {"match_date": "2023-11-19", "team1": "India", "team2": "New Zealand",
     "venue": "Wankhede Stadium, Mumbai",
     "result": "India won by 70 runs", "top_scorer": "Virat Kohli", "top_score": 117},
    {"match_date": "2023-10-08", "team1": "India", "team2": "Australia",
     "venue": "MA Chidambaram Stadium, Chennai",
     "result": "India won by 6 wickets", "top_scorer": "KL Rahul", "top_score": 97},
    {"match_date": "2023-09-12", "team1": "India", "team2": "Australia",
     "venue": "Pallekele International Cricket Stadium",
     "result": "India won by 5 wickets", "top_scorer": "Rohit Sharma", "top_score": 56},
    {"match_date": "2023-07-23", "team1": "Australia", "team2": "India",
     "venue": "Saurashtra Cricket Association Stadium, Rajkot",
     "result": "Australia won by 66 runs", "top_scorer": "Matthew Short", "top_score": 76},
    {"match_date": "2023-07-21", "team1": "Australia", "team2": "India",
     "venue": "Holkar Cricket Stadium, Indore",
     "result": "Australia won by 10 runs", "top_scorer": "Marnus Labuschagne", "top_score": 70},
    {"match_date": "2023-07-19", "team1": "Australia", "team2": "India",
     "venue": "ACA-VDCA Cricket Stadium, Visakhapatnam",
     "result": "India won by 5 wickets", "top_scorer": "Shubman Gill", "top_score": 58},
]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load data
# ─────────────────────────────────────────────────────────────────────────────
def load_matches(path: str = "match_data.csv") -> list[dict]:
    try:
        df = pd.read_csv(path)
        records = df.to_dict("records")
        print(f"[LOAD] Loaded {len(records)} matches from '{path}'.")
    except FileNotFoundError:
        records = FALLBACK_DATA
        print("[LOAD] 'match_data.csv' not found. Using built-in fallback data.")
    return records


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Convert match records to natural language sentences
# ─────────────────────────────────────────────────────────────────────────────
def record_to_sentence(record: dict) -> str:
    """
    Convert one row of match data into a descriptive English sentence.
    Example:
      "India vs Australia at M. Chinnaswamy Stadium, Bengaluru on 2024-03-17.
       India won by 99 runs. Top scorer: Virat Kohli with 100 runs."
    """
    team1 = record.get("team1", "Team A")
    team2 = record.get("team2", "Team B")
    venue = record.get("venue", "Unknown venue")
    date = record.get("match_date", "Unknown date")
    result = record.get("result", "Result unknown")
    scorer = record.get("top_scorer", "Unknown")
    score = record.get("top_score", "N/A")

    sentence = (
        f"{team1} vs {team2} at {venue} on {date}. "
        f"{result}. "
        f"Top scorer: {scorer} with {score} runs."
    )
    return sentence


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Generate embeddings (or keyword fallback)
# ─────────────────────────────────────────────────────────────────────────────
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def embed_sentences(sentences: list[str]) -> np.ndarray:
    """Generate vector embeddings using sentence-transformers."""
    print("[EMBED] Loading sentence-transformer model (all-MiniLM-L6-v2)...")
    print("        (First run downloads ~90 MB — subsequent runs are instant)")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(sentences, show_progress_bar=True)
    print(f"[EMBED] Generated {len(embeddings)} embeddings of dim {embeddings.shape[1]}.")
    return embeddings, model


def keyword_similarity(query: str, sentence: str) -> float:
    """Simple keyword overlap similarity (fallback when sbert not available)."""
    q_words = set(query.lower().split())
    s_words = set(sentence.lower().split())
    if not q_words:
        return 0.0
    return len(q_words & s_words) / len(q_words)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Semantic search function
# ─────────────────────────────────────────────────────────────────────────────
def semantic_search(
    query: str,
    sentences: list[str],
    embeddings_or_model,
    top_k: int = 3,
    use_sbert: bool = True,
) -> list[tuple[float, str]]:
    """
    Search for the top_k most semantically similar sentences to the query.

    Returns a list of (similarity_score, sentence) tuples sorted by relevance.
    """
    if use_sbert:
        model, all_embeddings = embeddings_or_model
        query_vec = model.encode([query])[0]
        scores = [cosine_similarity(query_vec, emb) for emb in all_embeddings]
    else:
        scores = [keyword_similarity(query, s) for s in sentences]

    ranked = sorted(enumerate(scores), key=lambda x: -x[1])
    results = [(scores[i], sentences[i]) for i, _ in ranked[:top_k]]
    return results


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Interactive search loop
# ─────────────────────────────────────────────────────────────────────────────
DEMO_QUERIES = [
    "Show me matches where the away team won",
    "Which matches had a top scorer above 100 runs?",
    "Matches played in Mumbai",
    "Australia winning matches in India",
]


def run_search_loop(sentences, search_func, use_sbert: bool):
    """Run interactive search or demo with preset queries."""
    print("\n" + "=" * 60)
    print("       SEMANTIC SEARCH — Cricket Match RAG System")
    print("=" * 60)
    print("Type a query to find relevant matches, or 'demo' to run preset")
    print("queries, or 'quit' to exit.\n")

    while True:
        try:
            query = input("Your query: ").strip()
        except (EOFError, KeyboardInterrupt):
            query = "demo"

        if not query:
            continue

        if query.lower() == "quit":
            print("Exiting search. Goodbye!")
            break

        if query.lower() == "demo":
            for q in DEMO_QUERIES:
                print(f"\n── Query: \"{q}\"")
                results = search_func(q)
                for rank, (score, sentence) in enumerate(results, 1):
                    method = f"similarity={score:.4f}" if use_sbert else f"keyword_score={score:.2f}"
                    print(f"  [{rank}] ({method})\n      {sentence}")
            break
        else:
            results = search_func(query)
            print(f"\n── Top {len(results)} results for: \"{query}\"")
            for rank, (score, sentence) in enumerate(results, 1):
                method = f"similarity={score:.4f}" if use_sbert else f"keyword_score={score:.2f}"
                print(f"  [{rank}] ({method})\n      {sentence}")
            print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Veloria Tech — Task 3: Semantic Search (RAG Layer)")
    print("=" * 60)

    # Step 1 — Load matches
    records = load_matches("match_data.csv")

    # Step 2 — Convert to sentences
    sentences = [record_to_sentence(r) for r in records]
    print(f"\n[SENTENCES] Generated {len(sentences)} match descriptions.")
    print("  Sample:", sentences[0])

    # Step 3 — Embed & Step 4 — Search
    if SBERT_AVAILABLE:
        embeddings, sbert_model = embed_sentences(sentences)
        search_func = lambda q: semantic_search(
            q, sentences, (sbert_model, embeddings), top_k=3, use_sbert=True
        )
        use_sbert = True
    else:
        print("[FALLBACK] Using keyword similarity instead of vector embeddings.")
        search_func = lambda q: semantic_search(
            q, sentences, None, top_k=3, use_sbert=False
        )
        use_sbert = False

    # Step 5 — Run search
    run_search_loop(sentences, search_func, use_sbert)

    print("\n[DONE] Task 3 complete.\n")
