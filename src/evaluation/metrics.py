"""
Evaluation metrics for text-to-SQL.

Beyond a single EX% number, we report:
- Valid SQL rate: % of predictions that run without error (separate from correctness)
- Hardness-stratified EX%: Spider labels examples easy/medium/hard/extra hard.
  Reporting per-hardness shows depth that a flat number hides.
- Timeout rate: queries that exceeded the 30s execution limit.
"""

from collections import defaultdict
from dataclasses import dataclass, field


HARDNESS_LEVELS = ["easy", "medium", "hard", "extra"]


@dataclass
class EvalResult:
    total: int = 0
    correct: int = 0
    valid_sql: int = 0
    timeouts: int = 0
    by_hardness: dict = field(default_factory=lambda: defaultdict(lambda: {"total": 0, "correct": 0}))

    @property
    def execution_accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def valid_sql_rate(self) -> float:
        return self.valid_sql / self.total if self.total else 0.0

    @property
    def timeout_rate(self) -> float:
        return self.timeouts / self.total if self.total else 0.0

    def hardness_ex(self, level: str) -> float:
        h = self.by_hardness.get(level, {})
        t = h.get("total", 0)
        c = h.get("correct", 0)
        return c / t if t else 0.0

    def update(self, comparison: dict, hardness: str = "unknown"):
        self.total += 1
        if comparison["predicted_valid"]:
            self.valid_sql += 1
        if comparison["predicted_error"] == "TIMEOUT":
            self.timeouts += 1
        if comparison["exact_match"]:
            self.correct += 1

        h = self.by_hardness[hardness]
        h["total"] += 1
        if comparison["exact_match"]:
            h["correct"] += 1

    def summary(self) -> dict:
        d = {
            "execution_accuracy": round(self.execution_accuracy * 100, 2),
            "valid_sql_rate": round(self.valid_sql_rate * 100, 2),
            "timeout_rate": round(self.timeout_rate * 100, 2),
            "total": self.total,
            "correct": self.correct,
        }
        for level in HARDNESS_LEVELS:
            if level in self.by_hardness:
                d[f"ex_{level}"] = round(self.hardness_ex(level) * 100, 2)
                d[f"total_{level}"] = self.by_hardness[level]["total"]
        return d

    def print_report(self):
        s = self.summary()
        print("\n" + "=" * 60)
        print(f"  Execution Accuracy : {s['execution_accuracy']:.2f}%  ({self.correct}/{self.total})")
        print(f"  Valid SQL Rate     : {s['valid_sql_rate']:.2f}%")
        print(f"  Timeout Rate       : {s['timeout_rate']:.2f}%")
        print("\n  Hardness Breakdown:")
        for level in HARDNESS_LEVELS:
            if f"ex_{level}" in s:
                n = s[f"total_{level}"]
                ex = s[f"ex_{level}"]
                print(f"    {level:<12} : {ex:.2f}%  (n={n})")
        print("=" * 60 + "\n")
