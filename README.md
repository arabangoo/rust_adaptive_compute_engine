# rust_adaptive_compute_engine

A Rust library that runs one computation on the CPU and the GPU at the same time, and uses a single device when splitting would be slower. It is also called ACE, the Adaptive Compute Engine.

You describe what happens to one row of data: matrix products, normalization, and elementwise functions. The engine compiles that description for both devices, measures them on the current machine, and divides the rows of each call between them. If no GPU is usable, the same program runs on the CPU.

| Property | Current source tree |
| --- | --- |
| Package version | `0.1.0`, alpha; see [CHANGELOG.md](CHANGELOG.md) |
| Rust | Edition 2024, Rust 1.89 or later |
| Default dependencies | `rayon`, `half`, and, through the `gpu` feature, `wgpu` 30, `pollster`, `bytemuck` |
| GPU access | DirectX 12, Vulkan, or Metal through `wgpu`; no vendor toolkit |
| Published package | None yet; depend on the Git repository |
| License | Apache-2.0 |

On a laptop whose CPU and integrated GPU have similar speed, a Qwen3-4B feed-forward block over 512 rows runs 1.6 times as fast as on the faster device alone. [Performance](#12-performance) has the conditions and the cases that do not gain.

## Research foundations

These references motivate the design. They do not certify results on other hardware.

| Reference | Connection to this library |
| --- | --- |
| Luk, Hong, and Kim, [Qilin](https://www.doi.org/10.1145/1669112.1669121), MICRO 2009 | Choosing the CPU and GPU shares of one kernel from measured execution times |
| Nozal and Bosque, [Exploiting co-execution with oneAPI](https://arxiv.org/abs/2106.01726), Euro-Par 2021 | One kernel shared by an Intel CPU and its integrated GPU; co-execution pays off with dynamic policies |
| [FusionML](https://arxiv.org/abs/2607.22785), 2026 preprint | Row splits for transformer prefill, ratios calibrated under contention, and a gate that keeps the baseline as an option |
| [Dispatch Overhead, Not Kernel Quality](https://arxiv.org/abs/2608.08730), 2026 preprint | The number of GPU dispatches can dominate; motivates one submission per program |
| [GPU Goldmines](https://arxiv.org/abs/2610.17321), 2026 preprint | Tuned settings transfer poorly between devices; motivates measuring on each machine |
| [Optimizing LLM Inference on Heterogeneous Edge SoCs](https://arxiv.org/abs/2612.05714), 2026 preprint | A device call can succeed and return a wrong answer; motivates the self test in the probe |

## Contents

1. [Capabilities and scope](#1-capabilities-and-scope)
2. [Quick start](#2-quick-start)
3. [Installation and features](#3-installation-and-features)
4. [Execution model](#4-execution-model)
5. [Describing a program](#5-describing-a-program)
6. [Weights](#6-weights)
7. [Policies, precision, and reproducibility](#7-policies-precision-and-reproducibility)
8. [Opening a GPU safely](#8-opening-a-gpu-safely)
9. [Failures and reports](#9-failures-and-reports)
10. [Rust API reference](#10-rust-api-reference)
11. [Bringing your own kernel](#11-bringing-your-own-kernel)
12. [Performance](#12-performance)
13. [Platform support, limits, and troubleshooting](#13-platform-support-limits-and-troubleshooting)
14. [Build and test](#14-build-and-test)
15. [Repository layout](#15-repository-layout)
16. [License](#16-license)

## 1. Capabilities and scope

- Compile a chain of row-wise operations once and run it on the CPU, the GPU, or both.
- Multiply by `f32`, Q4_K, and Q6_K weights. The quantized layouts match GGUF files byte for byte.
- Decide per call how many rows each device gets, from times measured on this machine, and keep adjusting as the machine heats up or gets busy.
- Test each GPU backend in a separate process first, so that a driver that crashes or computes wrong answers is found before your process touches it.
- Recompute the GPU's rows on the CPU when the GPU fails during a call.
- Plug in your own device code through the `Region` trait and use only the splitter.

| Good fit | Poor fit |
| --- | --- |
| Work where each output row depends on one input row: dense layers, activations, projections, feature transforms | Work that mixes rows: attention scores, sorting, prefix sums |
| Dozens of rows or more per call | One row per call, such as token-by-token text generation |
| CPU and GPU of comparable speed, typically an integrated GPU | A GPU many times faster than the CPU; the engine will mostly pick the GPU alone |

The gain of a split cannot exceed `1 + slower speed / faster speed`: 2 for equal devices, 1.2 when one is five times faster.

The library does not read model files, tokenize text, or generate tokens. It is the compute layer such a program calls.

## 2. Quick start

```rust,no_run
use rust_adaptive_compute_engine::*;

fn main() -> Result<()> {
    // Must come first: the engine may start this program again to test the GPU.
    probe_hook();
    let engine = Engine::default();

    // y = tanh(x * W + bias)
    let (inputs, outputs) = (768, 1024);
    let weight = Weight::from_f32(inputs, outputs, &vec![0.001; inputs * outputs])?;
    let mut b = ProgramBuilder::new(inputs);
    let x = b.input();
    let y = b.matmul(x, &weight)?;
    let bias = b.constant(vec![0.1; outputs]);
    let y = b.binary(Binary::Add, y, bias)?;
    let y = b.unary(Unary::Tanh, y)?;
    let kernel = engine.compile(&b.finish(y)?)?;

    let rows = 256;
    let input = vec![0.5; rows * inputs];
    let mut output = vec![0.0; rows * outputs];
    let report = kernel.run(&input, &mut output)?;
    println!("{:?}, {} rows on the GPU", report.elapsed, report.gpu_rows);
    Ok(())
}
```

Input and output are row-major `f32` slices. The number of rows follows from their length, so one kernel serves calls of any size.

The first run takes a few seconds to test the GPU, compile shaders, and measure both devices. The results go to a cache directory and are reused by later runs. [examples/quickstart.rs](examples/quickstart.rs) is a runnable version.

## 3. Installation and features

```toml
[dependencies]
rust_adaptive_compute_engine = { git = "https://github.com/arabangoo/rust_adaptive_compute_engine" }
```

| Feature | Default | Effect |
| --- | --- | --- |
| `gpu` | on | Adds the `wgpu` backend, `probe_hook`, `Backend`, `ProbeReport`, the GPU methods of `EngineBuilder`, and the `ace-probe` program |

With `default-features = false` the crate is a CPU engine without graphics dependencies. Programs, weights, policies, and `run_split` stay the same.

No compiler flags are needed. CPU kernels for AVX-512 and AVX2 are chosen at run time. On Windows the shaders compile with the compiler that ships with the system.

## 4. Execution model

1. **Lowering.** Unused operations are dropped, consecutive elementwise operations are fused, and intermediate values are assigned to reusable buffers. Both devices execute the same list of stages.
2. **Compilation.** The CPU backend repacks quantized weights for its integer kernels. The GPU backend uploads its own copy of the weights and builds the shaders.
3. **Measurement.** When a program shape is seen for the first time, both devices are timed at 16 and 128 rows. Programs with the same structure, widths, and formats share one record, so the repeated layers of a model are measured once.
4. **Splitting.** The first rows go to the GPU, in multiples of 16, and the rest to the CPU. Each device writes to its own part of the caller's output. All stages of the GPU part are sent in one submission, and only the final result is copied back.
5. **Learning.** Every call updates the record.

### How the automatic policy decides

Each device is modeled as a fixed cost plus a cost per row. Extra factors record how much each device slows down when both run, and how long it takes to start and join them.

- A split is used only if it is predicted to beat the faster single device by more than 5 percent.
- Small calls stay on the CPU because the fixed cost of a GPU call, about 4 ms on the test laptop, outweighs the work.
- Options that were not chosen are measured again now and then, because a record made on a cold, idle machine misleads on a hot, busy one. This costs about 1 percent of the run time.
- While both devices work, the CPU part leaves one thread free. With every core busy the graphics driver is not scheduled in time and the GPU part can take several times as long.

### Why programs matter

Splitting each matrix product separately pays the fixed GPU cost every time and moves every intermediate result between devices. Put as much row-wise work as you can into one program. For a gated feed-forward block, that means one program with three products instead of three programs.

## 5. Describing a program

`ProgramBuilder` records operations on one row. Every method returns a `Value` that later operations can use any number of times.

| Method | Result |
| --- | --- |
| `input()` | The input row |
| `constant(values)` | A vector shared by all rows, for biases and per-channel gains |
| `matmul(x, &weight)` | Matrix product with a [weight](#6-weights) |
| `rms_norm(x, eps)` | `x / sqrt(mean(x²) + eps)`; multiply by a constant to add a learned gain |
| `unary(op, x)` | `Silu`, `GeluTanh`, `Relu`, `Sigmoid`, `Tanh`, `Exp`, `Abs`, `Square`, `Scale(c)`, `Offset(c)` |
| `binary(op, a, b)` | `Add`, `Sub`, `Mul`, `Min`, `Max` on values of equal width |
| `finish(output)` | The `Program` |

`Program::matmul(&weight)` and `Program::gated_ffn(&gate, &up, &down)` build two common shapes. The second computes `down(silu(gate(x)) * up(x))`.

Width mismatches are reported by the method that causes them. A `Value` belongs to the builder that made it.

A pre-normalized feed-forward block with its residual connection:

```rust
use rust_adaptive_compute_engine::*;

fn block(gain: Vec<f32>, gate: &Weight, up: &Weight, down: &Weight) -> Result<Program> {
    let mut b = ProgramBuilder::new(gain.len());
    let x = b.input();
    let n = b.rms_norm(x, 1e-6)?;
    let gain = b.constant(gain);
    let n = b.binary(Binary::Mul, n, gain)?;
    let g = b.matmul(n, gate)?;
    let g = b.unary(Unary::Silu, g)?;
    let u = b.matmul(n, up)?;
    let h = b.binary(Binary::Mul, g, u)?;
    let d = b.matmul(h, down)?;
    let y = b.binary(Binary::Add, x, d)?;
    b.finish(y)
}
```

## 6. Weights

A `Weight` holds the coefficients of a matrix product. The `inputs` coefficients of one output are contiguous, which is the order GGUF tensors use.

| Format | Bytes | Requirement |
| --- | --- | --- |
| `Format::F32` | 4 per coefficient, little endian | None |
| `Format::Q4K` | 144 per 256 coefficients, GGUF Q4_K | `inputs` is a multiple of 256 |
| `Format::Q6K` | 210 per 256 coefficients, GGUF Q6_K | `inputs` is a multiple of 256 |

```rust
use rust_adaptive_compute_engine::*;

fn from_gguf(tensor: &[u8], inputs: usize, outputs: usize) -> Result<Weight> {
    Weight::new(Format::Q4K, inputs, outputs, tensor)
}
```

`Weight::new` checks the length. Clones share the bytes. After `compile`, the kernel owns what it needs: drop the `Program` and the `Weight` to free the original, except for `F32` weights and `Precision::Exact`, which keep reading it.

Memory per compiled program is one CPU copy plus, with a GPU, one GPU copy. On an integrated GPU both live in system memory.

## 7. Policies, precision, and reproducibility

`kernel.run` uses `Policy::Auto`. `kernel.run_with` takes any policy.

| Policy | Behavior |
| --- | --- |
| `Policy::Auto` | Picks the CPU, the GPU, or a split from the measurements |
| `Policy::Cpu` | CPU only |
| `Policy::Gpu` | GPU only; returns an error instead of falling back |
| `Policy::Split(share)` | Gives that share of the rows to the GPU, rounded down to a multiple of 16 |

`Precision` selects the arithmetic of the CPU backend. The GPU always computes in `f32`.

| Precision | CPU arithmetic for quantized weights | Relative error allowed by the tests |
| --- | --- | --- |
| `Fast` (default) | Activations rounded to 8 bits per block of 256, then integer products | 2e-2 for one product |
| `Exact` | `f32` activations | 3e-6 |

With `Fast`, rows computed by the CPU carry more error than rows computed by the GPU. This is the usual trade of quantized CPU inference. Use `Exact` when both devices must agree closely, and expect the CPU to be three to four times slower.

**For reproducible output, avoid `Policy::Auto`.** It moves the boundary between the devices from call to call, and the two devices round differently. A single device or a fixed `Policy::Split` gives the same result every time on the same machine. A share of the rows is not a fixed number of rows: the boundary changes with the length of the call.

## 8. Opening a GPU safely

Some drivers terminate the process while a device is being created. No Rust error handling can catch that. Others run a shader without an error and return wrong numbers. Both happened on the laptop used to develop this library. The engine therefore tests a backend in a child process before opening it.

1. The child opens the device, runs every kind of shader, and compares the results with the CPU.
2. If it dies, hangs, or gets a wrong answer, the backend is skipped. The engine tries the next one and finally settles for the CPU.
3. The verdict is stored with the adapter name and driver version. A new driver is tested again. A failure is tested again after seven days.
4. A marker file exists while your process opens the device. If the process dies at that point, the next run finds the marker and avoids the backend.

The child process can be started in three ways:

| Setup | When to use it |
| --- | --- |
| Call `probe_hook()` first in `main` | Normal programs; the program tests with a copy of itself |
| Ship `ace-probe` in the same directory as the program | `main` cannot be changed |
| `Engine::builder().probe_program(path)` | The probe lives elsewhere, for example in tests or language bindings |

Without any of them the engine does not use the GPU, and `probe_reports()` says so.

The probe lowers the risk but proves nothing. A driver that crashes only sometimes can pass the test and still take down your process. If that is unacceptable, use `Engine::builder().cpu_only()`.

To see what this machine offers:

```bash
cargo run --release --bin ace-probe
```

## 9. Failures and reports

`run` returns a `Report` with the number of rows, the GPU's share, the elapsed time, and an `Outcome`:

- `Outcome::AsPlanned { cpu, gpu }` has the time each device spent. A device without rows reports zero.
- `Outcome::Recovered { rows, cause }` means the GPU failed and the CPU recomputed its rows. The output is correct. Do not use such a call to judge GPU speed.

After three failures in a row, `Policy::Auto` stops calling the GPU for that kernel. Waiting for the GPU has a time limit, 60 seconds unless changed with `gpu_timeout`.

| Error | Meaning |
| --- | --- |
| `Error::Shape` | A length or width does not match |
| `Error::Unsupported` | The device, backend, or option is not available |
| `Error::DeviceLost` | The GPU stopped working; later calls on it fail too |
| `Error::OutOfMemory` | A memory budget or device limit was exceeded |

A program that does not fit on the GPU still compiles. It runs on the CPU, and `kernel.gpu_error()` explains why.

## 10. Rust API reference

| Item | Purpose |
| --- | --- |
| `Engine::default()`, `Engine::builder()` | Create an engine; clones share devices and records |
| `Engine::compile(&program)` | Build a `Kernel` for both devices |
| `Engine::gpu_name()`, `Engine::probe_reports()` | Which GPU is used, and why others are not |
| `Kernel::run`, `Kernel::run_with` | Execute; callable from several threads |
| `Kernel::planned_gpu_rows(rows)` | What `Policy::Auto` would currently give the GPU |
| `Kernel::gpu_error()` | Why this kernel cannot use the GPU |
| `run_split`, `Region`, `Timing` | The splitter without the engine |

`EngineBuilder` options:

| Method | Default |
| --- | --- |
| `precision(Precision)` | `Fast` |
| `threads(n)` | Number of logical processors |
| `cache_dir(Option<PathBuf>)` | The user's cache directory; `None` stores nothing and tests the GPU every time |
| `cpu_only()` | GPU enabled |
| `backends(&[Backend])` | Windows: DirectX 12, then Vulkan. Apple systems: Metal. Others: Vulkan |
| `gpu_memory_budget(bytes)` | Unlimited; counts weight copies, not temporary buffers |
| `gpu_timeout(duration)` | 60 seconds, for the probe and for each submission |
| `probe_program(path)` | See [Opening a GPU safely](#8-opening-a-gpu-safely) |

Environment variables:

| Name | Effect |
| --- | --- |
| `ACE_CACHE_DIR` | Where to keep probe verdicts and measurements; delete the contents to start over |
| `ACE_SIMD` | `avx2` or `portable` selects a lower CPU kernel, for testing |
| `ACE_ALLOW_SOFTWARE` | `1` accepts a software GPU, for testing without hardware |

## 11. Bringing your own kernel

If you already have code for two devices, implement `Region` for each and call `run_split`. The rows of the two parts cannot overlap: the output is divided with `split_at_mut`, so the borrow checker enforces it. If the second region returns an error or panics, the first one recomputes its rows.

```rust
use rust_adaptive_compute_engine::*;

struct Luminance;

impl Region for Luminance {
    fn input_width(&self) -> usize {
        3
    }
    fn output_width(&self) -> usize {
        1
    }
    // Receives only its own rows. Each output row must depend on one input row.
    fn run(&self, input: &[f32], output: &mut [f32]) -> Result<Timing> {
        for (rgb, y) in input.chunks_exact(3).zip(output) {
            *y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        }
        Ok(Timing::default())
    }
}

let pixels = vec![1.0; 3 * 100];
let mut gray = vec![0.0; 100];
// The second argument is normally the implementation for the other device.
let outcome = run_split(&Luminance, &Luminance, 40, &pixels, &mut gray)?;
assert!(matches!(outcome, Outcome::AsPlanned { .. }));
# Ok::<(), Error>(())
```

`run_split` does not check that the two regions compute the same function. [examples/custom_region.rs](examples/custom_region.rs) also shows recovery from a failure.

## 12. Performance

Measured on 2026-12-26 with an Intel Core i7-1195G7 (4 cores, 8 threads), its Iris Xe integrated GPU with driver 30.0.100.9836 from 2021, 32 GB LPDDR4x-4267, Windows 11 on AC power, and `Precision::Fast`. One laptop does not predict yours: run the benchmark.

### One program, devices interleaved

Medians in milliseconds. Weights are random but have the shapes and format (Q4_K) of Qwen3-4B. The gain compares `Auto` with the faster single device.

| Program | Rows | CPU | GPU | Auto | Rows on the GPU | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2560 to 1024 product | 128 | 1.03 | 4.96 | 1.10 | 0 | 0.94 |
| 2560 to 9728 product | 512 | 48.5 | 53.7 | 29.5 | 208 | 1.65 |
| Gated feed-forward | 128 | 38.6 | 36.3 | 24.8 | 48 | 1.47 |
| Gated feed-forward | 512 | 166.0 | 159.6 | 98.5 | 240 | 1.62 |

The first row is a case where a split cannot win. The engine kept it on the CPU; the difference to `CPU` is noise of about 0.1 ms.

### Sustained load

A laptop slows down as it heats up. Running each option without pause for 5 seconds, in forward and then reverse order, the 512-row feed-forward took 173 ms on the CPU, 144 ms on the GPU, and 109 ms with `Auto`: a gain of 1.32.

### Inside a language model

The prompt-processing products of [rust_ai_serving_engine](https://github.com/arabangoo/rust_ai_serving_engine) 0.2.0 were replaced by ACE kernels in a test copy: one program per feed-forward block, one per attention projection. The baseline is the unmodified engine on the CPU, which uses the kernels of `candle` 0.11.1. Each value is the median of three runs; two values mean the comparison was repeated in reverse order.

| Model and prompt | Baseline, time to first token | With ACE | Speedup |
| --- | ---: | ---: | ---: |
| Qwen3-4B Q4_K_M, 512 tokens | 10.69 s, 13.17 s | 7.57 s, 8.31 s | 1.50 |
| Qwen3-4B Q4_K_M, 128 tokens | 3.07 s, 2.64 s | 2.14 s, 1.93 s | 1.40 |
| Qwen3-1.7B Q4_K_M, 512 tokens | 4.02 s | 2.96 s | 1.36 |

The first four generated tokens were the same in every run. Generation speed after the first token does not improve, because it processes one row at a time and is limited by memory bandwidth. The published serving engine does not use ACE yet.

### What was not measured

- Other engines on the same GPU, such as llama.cpp or OpenVINO. If one of them is faster on the GPU alone, its kernels are better than the ones here.
- Discrete GPUs, other integrated GPUs, and energy use.
- `Precision::Exact` gains nothing from a split on this laptop. Its CPU kernel is about three times slower than the GPU, and `Auto` chooses the GPU alone.

### Benchmark

```bash
cargo run --release --example bench                          # the first table
cargo run --release --example bench -- ffn 512 15            # program, rows, repetitions
cargo run --release --example bench -- ffn 512 6 sustained   # 6 seconds per option
cargo run --release --example bench -- ffn 512 9 exact       # f32 on both devices
```

## 13. Platform support, limits, and troubleshooting

| Platform | Status |
| --- | --- |
| Windows x86-64, DirectX 12 | Tested on a real GPU |
| Linux x86-64, Vulkan | Tested with a software GPU only |
| macOS, Metal | Never run by the authors; the CI workflow builds and tests it |
| ARM CPUs | Work through portable code without hand-written vector kernels, so expect low CPU speed |
| NPUs | Not supported |

### Known limits

- One engine runs one GPU call at a time. Concurrent calls are allowed and wait their turn.
- `Policy::Auto` reacts to load and temperature only through measured times, so it needs several calls to adapt.
- Measurements belong to one machine. Do not copy the cache directory to another.
- Rows are split between one CPU and one GPU. Several GPUs are not used together.
- A GPU call handles at most 1024 rows per submission; longer inputs are processed in pieces.
- The library is alpha. The API and the cache format can change between versions.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| `gpu_name()` is `None` | Print `probe_reports()`, or run `ace-probe` |
| "no probe is available" | Call `probe_hook()` first in `main`, or pass `probe_program` |
| "remembered; delete the probe cache to retry" | The backend failed within the last seven days; update the driver, then empty the cache directory |
| The program seems to start twice | Expected during the probe; `probe_hook()` must run before anything with side effects |
| `gpu_rows` is always 0 | The calls may be too small; compare `Policy::Cpu` and `Policy::Split(0.5)`, and merge operations into one program |
| Output differs slightly between runs | See [reproducibility](#7-policies-precision-and-reproducibility) |
| The first call to `compile` is slow | Shader compilation and measurement; later programs of the same shape reuse both |

## 14. Build and test

```bash
cargo test --release                      # includes the GPU if one is usable
cargo test --no-default-features          # CPU only
ACE_SIMD=portable cargo test --no-default-features
cargo clippy --all-targets
```

Test in release mode too. Shader optimization is enabled only there, and during development an optimized shader returned wrong answers that the debug build did not show.

| Variable for tests | Effect |
| --- | --- |
| `ACE_REQUIRE_GPU=1` | Fail instead of skipping when no GPU is usable |
| `ACE_ALLOW_SOFTWARE=1` | Accept a software GPU such as Mesa's llvmpipe |

The correctness tests compare every format and operation with double-precision references that do not share code with the engine. The probe tests start children that crash, hang, and answer nonsense. `unsafe` code is denied except in the CPU vector kernels, which are tested against portable code.

## 15. Repository layout

| Path | Responsibility |
| --- | --- |
| [src/program.rs](src/program.rs) | Program builder, lowering, fusion, buffer assignment |
| [src/weight.rs](src/weight.rs) | Weight formats and decoding |
| [src/region.rs](src/region.rs) | The `Region` trait and timings |
| [src/scheduler.rs](src/scheduler.rs) | Row split and recovery |
| [src/cost.rs](src/cost.rs) | Time model, choice of the split, budgeted re-measurement |
| [src/engine.rs](src/engine.rs) | Engine, kernels, policies, thread pools |
| [src/probe.rs](src/probe.rs) | Child-process test, stored verdicts, crash markers |
| [src/store.rs](src/store.rs) | Cache files |
| [src/backend/cpu](src/backend/cpu) | Integer and `f32` kernels, elementwise operations |
| [src/backend/gpu](src/backend/gpu) | Shader generation and `wgpu` execution |
| [src/bin/ace-probe.rs](src/bin/ace-probe.rs) | Diagnostic program and probe child |
| [examples](examples) | Quick start, custom region, benchmark |
| [tests](tests) | Correctness and fault injection |

## 16. License

[Apache-2.0](LICENSE)
