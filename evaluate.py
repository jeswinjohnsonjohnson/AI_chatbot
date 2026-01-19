import time
import pandas as pd
from trained_chatbot import hybrid_answer  # change if your file name differs

TEST_FILE = "test_cases.csv"
OUT_FILE = "eval_results.csv"

def contains_keyword(answer: str, keyword: str) -> bool:
    if pd.isna(keyword) or str(keyword).strip() == "":
        return True
    return str(keyword).lower() in str(answer).lower()

def main():
    # Try common separators (comma first, then semicolon)
    try:
        df = pd.read_csv(TEST_FILE)
        if len(df.columns) == 1 and ";" in df.columns[0]:
            raise ValueError("Looks like semicolon-separated file")
    except Exception:
        df = pd.read_csv(TEST_FILE, sep=";")

    # Clean column names (removes hidden spaces)
    df.columns = df.columns.str.strip()

    # Auto-detect the right column names
    if "query" in df.columns:
        query_col = "query"
    elif "text" in df.columns:
        query_col = "text"
    else:
        raise ValueError(f"No 'query' or 'text' column found. Columns: {list(df.columns)}")

    if "expected_intent" in df.columns:
        expected_intent_col = "expected_intent"
    elif "intent" in df.columns:
        expected_intent_col = "intent"
    else:
        raise ValueError(f"No 'expected_intent' or 'intent' column found. Columns: {list(df.columns)}")

    keyword_col = "expected_keyword" if "expected_keyword" in df.columns else None

    results = []
    intent_correct = 0
    answer_correct = 0
    fallback_count = 0
    times = []

    for _, row in df.iterrows():
        query = str(row[query_col]).strip()
        expected_intent = str(row[expected_intent_col]).strip()
        expected_keyword = str(row[keyword_col]).strip() if keyword_col else ""

        start = time.perf_counter()
        pred_intent, answer, conf = hybrid_answer(query)
        end = time.perf_counter()

        latency = end - start
        times.append(latency)

        intent_ok = (str(pred_intent).strip() == expected_intent)
        answer_ok = contains_keyword(answer, expected_keyword)

        if str(pred_intent).strip().lower() == "unknown":
            fallback_count += 1

        intent_correct += int(intent_ok)
        answer_correct += int(answer_ok)

        results.append({
            "query": query,
            "expected_intent": expected_intent,
            "pred_intent": pred_intent,
            "confidence": round(float(conf), 4) if conf is not None else None,
            "latency_ms": round(latency * 1000, 2),
            "intent_correct": intent_ok,
            "answer_keyword": expected_keyword,
            "answer_contains_keyword": answer_ok,
            "answer": answer
        })

    total = len(df)
    if total == 0:
        raise ValueError("Test file is empty.")

    intent_acc = intent_correct / total
    answer_hit = answer_correct / total
    fallback_rate = fallback_count / total

    avg_ms = (sum(times) / len(times)) * 1000
    p95_index = max(0, int(0.95 * len(times)) - 1)
    p95_ms = sorted(times)[p95_index] * 1000
    max_ms = max(times) * 1000

    out_df = pd.DataFrame(results)
    out_df.to_csv(OUT_FILE, index=False)

    print("\n✅ HYBRID CHATBOT EVALUATION RESULTS")
    print(f"Total test queries: {total}")
    print(f"Intent accuracy: {intent_acc:.3f}")
    print(f"Answer hit rate (keyword-based): {answer_hit:.3f}")
    print(f"Fallback rate: {fallback_rate:.3f}")
    print("\n⏱️ SPEED (LATENCY)")
    print(f"Average: {avg_ms:.2f} ms")
    print(f"P95: {p95_ms:.2f} ms")
    print(f"Max: {max_ms:.2f} ms")
    print(f"\nSaved detailed results to: {OUT_FILE}")

if __name__ == "__main__":
    main()
