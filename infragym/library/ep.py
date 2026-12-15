"""JSON payload for token arrivals at any compatible routing block."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenBatch:
    batch_id: str
    tokens_by_rank: tuple[int, ...]
    hidden_bytes: int
    at_ns: int = 0
    scores: tuple[tuple[float, ...], ...] | None = None

    def payload(self):
        values = [self.batch_id, self.tokens_by_rank, self.hidden_bytes]
        if self.scores is not None:
            values.append(self.scores)
        return values
