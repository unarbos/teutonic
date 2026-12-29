import pytest
import torch

from teutonic_m1.sync.benchmark_batches import benchmark


class Evaluator:
    device = torch.device("cpu")
    batch_size = 7

    def evaluate_sequences(self, seqs):
        vec = [float(s[0]) + (self.batch_size - 1) / 4 for s in seqs]
        return sum(vec) / len(seqs), vec, sum(len(s)-1 for s in seqs)


def test_benchmark_checks_loss_and_order():
    e = Evaluator()
    data = [[i, 4, 5] for i in range(8)]
    result = benchmark(e, data)
    assert [x["max_abs_seq_loss_diff"] for x in result] == [0, .25, .75]
    assert [x["abs_mean_loss_diff"] for x in result] == [0, .25, .75]
    assert all(x["tokens"] == 16 for x in result)
    assert e.batch_size == 7
    with pytest.raises(ValueError):
        benchmark(e, data, [1, 3])


def test_restore_on_failure():
    class Bad(Evaluator):
        def evaluate_sequences(self, rows):
            if self.batch_size > 1:
                raise RuntimeError("error")
            return super().evaluate_sequences(rows)

    e = Bad()
    with pytest.raises(RuntimeError, match="error"):
        benchmark(e, [[1, 2]] * 4)
    assert e.batch_size == 7
