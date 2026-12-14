"""Track paired scoring while the final document count is still unknown."""

import threading


class DocumentProgress:
    def __init__(self, total, emit, *, token_budget=None):
        self.total, self.emit = total, emit
        self.token_budget = token_budget
        self.percent = 0.0
        self.paired_done = 0
        self.provisional = {}
        self.lock = threading.RLock()

    def __call__(self, event):
        with self.lock:
            event = dict(event)
            if event.get("phase") == "scoring":
                event["phase"] = "paired_scoring"
            event.update(self.provisional)
            event.update(done=self.paired_done, total=self.total, percent=self.percent)
            self.emit(event)

    def selected(self, count):
        with self.lock:
            self.total = count
            if not self.paired_done:
                self({"phase": "sampling_documents"})

    def begin_paired(self):
        self({"phase": "paired_prepare"})

    def paired_scored(self, count, provisional, *, input_tokens=0, complete=False):
        with self.lock:
            self.paired_done = count
            if complete:
                self.percent = 100.0
            elif self.token_budget is not None:
                self.percent = min(99.0, 100.0 * input_tokens / max(1, self.token_budget))
            else:
                self.percent = 100.0 * count / max(1, self.total)
            self.provisional.update(provisional)
            self({"phase": "paired_scoring"})

    def receipt_written(self, count):
        # Scoring is complete; done/total now describe rows written in the receipt phase.
        self.emit({**self.provisional, "phase": "building_receipt", "done": count,
                   "total": self.total, "percent": 100.0})
