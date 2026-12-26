# Changelog

## 0.1.0 (2026-12-26)

First version.

- `ProgramBuilder` for row-wise computations, with fusion of elementwise operations
- CPU backend: `f32` kernels and 8-bit integer kernels for Q4_K and Q6_K, selected at run time among AVX-512, AVX2, and portable code
- GPU backend on `wgpu`: `f32`, Q4_K, and Q6_K products, one submission per program
- Automatic choice of the CPU, the GPU, or a split, with a cost model that keeps learning
- GPU probe in a child process that detects crashes, hangs, and wrong answers before the device is opened
- Recovery on the CPU when the GPU fails during a call
- `Region` and `run_split` for custom kernels
- `ace-probe` diagnostic program and a benchmark example
