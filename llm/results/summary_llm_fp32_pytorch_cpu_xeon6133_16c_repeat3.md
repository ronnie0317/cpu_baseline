# CPU LLM FP32 GEMM Summary, repeat=3

| model | backend | threads | ops | gemm count | latency ms | work TFLOP | avg TFLOP/s | util % | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-MoE-16B | pytorch_cpu | 16 | 9 | 232 | 711.5910246 | 0.8424846787 | 1.18394506 | 46.24785392 | ok |
| LLaMA-7B | pytorch_cpu | 16 | 6 | 71 | 1378.557532 | 1.932735283 | 1.401998276 | 54.76555764 | ok |
| Qwen2-7B | pytorch_cpu | 16 | 7 | 63 | 1499.672817 | 2.149631132 | 1.433400077 | 55.99219051 | ok |
