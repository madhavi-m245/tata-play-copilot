# prompt_classification.py - Part D Task 2
import sqlite3, re, os
import pandas as pd
from llm_client import MockLLM

# Load 146 tickets from DB
conn = sqlite3.connect("data/tataplay.db")
tickets = pd.read_sql("SELECT * FROM tickets LIMIT 146", conn)
print(f"Tickets loaded: {len(tickets)}")
print(tickets.columns.tolist())

text_col = [c for c in tickets.columns if 'text' in c.lower() or 'issue' in c.lower() or 'desc' in c.lower() or 'complaint' in c.lower()][0]
label_col = [c for c in tickets.columns if 'categor' in c.lower()][0] if any('categor' in c.lower() for c in tickets.columns) else None
print(f"Text col: {text_col}, Label col: {label_col}")

WEAK_PROMPT = "Classify this: {ticket}"

STRONG_PROMPT = """You are a Tata Play support classifier.
Classify the ticket into ONE category: billing, signal, plan_change, cancellation, other.
Return ONLY in format: Category: <category>
Ticket: {ticket}"""

FEWSHOT_PROMPT = """You are a Tata Play support classifier.
Example 1: Ticket: Double charged for recharge -> Category: billing
Example 2: Ticket: No signal since morning -> Category: signal
Example 3: Ticket: Want to cancel my connection -> Category: cancellation
Example 4: Ticket: Want to change my plan -> Category: plan_change
Now classify. Return ONLY in format: Category: <category>
Ticket: {ticket}"""

def run_prompt(name, template, llm):
    valid, correct = 0, 0
    results = []
    for _, row in tickets.iterrows():
        prompt = template.format(ticket=row[text_col])
        try:
            out = llm.invoke(prompt)
        except Exception:
            out = ""
        m = re.search(r'"category"\s*:\s*"(\w+)"', out) or re.search(r'Category:\s*(\w+)', out)
        if m:
            valid += 1
            pred = m.group(1).lower()
            results.append(pred)
            if label_col and pred == str(row[label_col]).lower():
                correct += 1
        else:
            results.append("invalid")
    print(f"{name}: Valid={valid}/146, Correct={correct}, RateLimits={llm.rate_limit_hits}")
    return results

os.makedirs("outputs", exist_ok=True)

for name, tmpl in [("weak", WEAK_PROMPT), ("strong_zero_shot", STRONG_PROMPT), ("few_shot", FEWSHOT_PROMPT)]:
    llm = MockLLM()
    run_prompt(name, tmpl, llm)

# Final CSV with few-shot (best)
llm = MockLLM()
final_preds = run_prompt("few_shot_final", FEWSHOT_PROMPT, llm)
out = tickets.copy()
out["predicted_category"] = final_preds
out.to_csv("outputs/ticket_classification.csv", index=False)
print("Saved: outputs/ticket_classification.csv")