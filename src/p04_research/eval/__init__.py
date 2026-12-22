"""K11 akademik değerlendirme modülü (tek ajan vs çok ajanlı karşılaştırma)."""

from p04_research.eval.benchmark_dataset import BENCHMARK_CASES
from p04_research.eval.metrics import MethodMetrics, evaluate_method_runs


def __getattr__(name: str):
    # CLI çalıştırıldığında runner modülünün iki kez yüklenmesini önle.
    if name == "run_benchmark":
        from p04_research.eval.runner import run_benchmark

        return run_benchmark
    raise AttributeError(name)


__all__ = ["BENCHMARK_CASES", "MethodMetrics", "evaluate_method_runs", "run_benchmark"]
