# CPU LLM FP32 GEMM Summary, repeat=3

| model | backend | threads | ops | gemm count | latency ms | work TFLOP | avg TFLOP/s | util % | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-MoE-16B | openblas | 16 | 9 | 232 | 840.7956427 | 0.8424846787 | 1.002008854 | 39.14097087 | ok |
| LLaMA-7B | openblas | 16 | 6 | 71 | 1634.175565 | 1.932735283 | 1.182697456 | 46.19911936 | ok |
| Qwen2-7B | openblas | 16 | 7 | 63 | 1734.188734 | 2.149631132 | 1.239560083 | 48.42031576 | ok |
