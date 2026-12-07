# llm_client.py - Part D Task 1
import hashlib, time

class RateLimitError(Exception):
    pass

class MockLLM:
    """Deterministic mock LLM - same input = same output"""
    def __init__(self, cache=None):
        self.cache = cache if cache is not None else {}
        self.call_count = 0
        self.rate_limit_hits = 0
        
        def reset(self):
            self.cache = {}
            self.call_count = 0
            self.rate_limit_hits = 0

    def _rate_limit_check(self):
        self.call_count += 1
        if self.call_count % 8 == 0:
            self.rate_limit_hits += 1
            raise RateLimitError("429 Rate limit - retry after 1s")

    def invoke(self, prompt: str) -> str:
        key = hashlib.md5(prompt.encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        for attempt in range(3):
            try:
                self._rate_limit_check()
                result = self._generate(prompt)
                self.cache[key] = result
                return result
            except RateLimitError:
                time.sleep(0.1 * (2 ** attempt))
                continue
        result = self._generate(prompt)
        self.cache[key] = result
        return result

    def _generate(self, prompt: str) -> str:
        text = prompt.lower()
        if "ticket:" in text:
            text = text.split("ticket:")[-1]
        if any(w in text for w in ["refund", "double charg", "charged twice", "deduct", "payment", "bill", "charged", "money", "amount", "price", "recharge fail", "debit"]):
            cat = "billing"
        elif any(w in text for w in ["signal", "no signal", "dish", "antenna", "channel not", "black screen", "no picture", "buffer", "freez", "picture", "screen", "set top", "stb"]):
            cat = "signal"
        elif any(w in text for w in ["cancel", "disconnect", "deactivat", "close my", "stop service", "remove connection"]):
            cat = "cancellation"
        elif any(w in text for w in ["change plan", "upgrade", "downgrade", "change my plan", "new plan", "add channel", "remove channel", "package", "switch plan"]):
            cat = "plan_change"
        else:
            cat = "other"
        if "classify this:" in prompt.lower() and "category" not in prompt.lower():
            return "I think this is about " + cat
        if "example" in prompt.lower():
            return f'{{"category": "{cat}", "urgency": 3, "wants_refund": false}}'
        return f'Category: {cat}'

if __name__ == "__main__":
    llm = MockLLM()
    print(llm.invoke("Classify this: My signal is gone"))
    print("Cache size:", len(llm.cache))
    print("Calls:", llm.call_count)