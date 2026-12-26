use crate::backend::cpu::{CpuRegion, Precision};
#[cfg(feature = "gpu")]
use crate::backend::gpu::{Gpu, GpuRegion, TILE};
use crate::cost::{Line, Planner, Profile, Sample};
use crate::error::{Error, Result};
#[cfg(feature = "gpu")]
use crate::probe::{self, Backend, ProbeReport};
use crate::program::Program;
use crate::region::{Region, Timing};
use crate::scheduler::{Outcome, run_split};
use crate::store;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// 자동 선택은 이만큼 잇달아 실패한 GPU를 더 부르지 않는다.
const GIVE_UP: u32 = 3;
/// 처음 보는 묶음을 재는 행 수.
const CALIBRATE: [usize; 2] = [16, 128];

/// 행을 어느 장치에 맡길지.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Policy {
    /// 측정한 비용으로 단일 장치와 분할 가운데 고르고, 실행할 때마다 고친다.
    #[default]
    Auto,
    Cpu,
    /// GPU만 쓴다. 실패하면 CPU로 바꾸지 않고 오류를 돌려준다.
    Gpu,
    /// 이 비율만큼 GPU에 맡긴다. 실행마다 같은 행을 나누므로 결과를 재현할 수 있다.
    Split(f32),
}

/// 한 번 실행한 기록.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub rows: usize,
    /// GPU가 맡은 행. 실패해서 CPU가 다시 계산한 행도 포함한다.
    pub gpu_rows: usize,
    pub elapsed: Duration,
    pub outcome: Outcome,
}

/// [`Engine`]의 설정.
#[derive(Debug, Clone)]
pub struct EngineBuilder {
    precision: Precision,
    cache_dir: Option<PathBuf>,
    threads: usize,
    #[cfg(feature = "gpu")]
    gpu: GpuSettings,
}

#[cfg(feature = "gpu")]
#[derive(Debug, Clone)]
struct GpuSettings {
    enabled: bool,
    budget: usize,
    probe: probe::Settings,
}

impl EngineBuilder {
    /// CPU 산술의 정밀도. 기본은 [`Precision::Fast`]다.
    pub fn precision(mut self, precision: Precision) -> Self {
        self.precision = precision;
        self
    }

    /// 탐침 결과와 성능 기록을 둘 폴더. `None`이면 저장하지 않고 엔진을 만들 때마다 다시 시험한다.
    pub fn cache_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.cache_dir = dir;
        self
    }

    /// CPU가 쓸 스레드 수. 기본은 논리 코어 수다.
    ///
    /// GPU와 나눠 계산하는 동안에는 하나를 비운다. 모든 코어가 바쁘면 드라이버가 제때 실행되지
    /// 못해 GPU 쪽이 몇 배 느려진다.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// GPU를 열지 않는다.
    #[cfg(feature = "gpu")]
    pub fn cpu_only(mut self) -> Self {
        self.gpu.enabled = false;
        self
    }

    /// 시도할 백엔드와 순서.
    #[cfg(feature = "gpu")]
    pub fn backends(mut self, backends: &[Backend]) -> Self {
        self.gpu.probe.backends = backends.to_vec();
        self
    }

    /// GPU에 올릴 가중치 총량의 상한. 넘는 묶음은 CPU로만 실행한다.
    #[cfg(feature = "gpu")]
    pub fn gpu_memory_budget(mut self, bytes: usize) -> Self {
        self.gpu.budget = bytes;
        self
    }

    /// 탐침과 실행 한 번을 기다리는 시간. 넘으면 그 GPU를 더 쓰지 않는다.
    #[cfg(feature = "gpu")]
    pub fn gpu_timeout(mut self, timeout: Duration) -> Self {
        self.gpu.probe.timeout = timeout;
        self
    }

    /// 시험용으로 띄울 `ace-probe`의 경로. [`crate::probe_hook`]을 부를 수 없을 때 쓴다.
    #[cfg(feature = "gpu")]
    pub fn probe_program(mut self, path: impl Into<PathBuf>) -> Self {
        self.gpu.probe.program = Some(path.into());
        self
    }

    /// 엔진을 만든다. 처음 보는 GPU면 별도 프로세스에서 시험하느라 몇 초가 걸릴 수 있다.
    pub fn build(self) -> Engine {
        #[cfg(feature = "gpu")]
        let mut reports = vec![];
        #[cfg(feature = "gpu")]
        let gpu = self
            .gpu
            .enabled
            .then(|| probe::open(&self.gpu.probe, self.cache_dir.as_deref(), &mut reports))
            .flatten();
        #[cfg(feature = "gpu")]
        let shares = gpu.is_some() && self.threads > 1;
        #[cfg(not(feature = "gpu"))]
        let shares = false;
        let alone = pool(self.threads);
        let shared = if shares {
            pool(self.threads - 1)
        } else {
            alone.clone()
        };
        Engine(Arc::new(Inner {
            precision: self.precision,
            threads: self.threads,
            alone,
            shared,
            #[cfg(feature = "gpu")]
            budget: self.gpu.budget,
            #[cfg(feature = "gpu")]
            gpu,
            #[cfg(feature = "gpu")]
            reports,
            profile_file: self.cache_dir.map(|d| d.join("profiles.txt")),
            profiles: Mutex::default(),
        }))
    }
}

/// 장치와 성능 기록을 가진 엔진. 복제해도 같은 엔진을 가리킨다.
#[derive(Clone)]
pub struct Engine(Arc<Inner>);

type Pool = Option<Arc<rayon::ThreadPool>>;

/// 스레드를 만들 수 없는 환경이면 `None`이고, 그때는 rayon의 전역 풀을 쓴다.
fn pool(threads: usize) -> Pool {
    let name = |i| format!("ace-cpu-{i}");
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(name)
        .build()
        .ok()
        .map(Arc::new)
}

/// CPU 묶음을 정해진 풀에서 실행한다.
struct Pooled<'a>(&'a CpuRegion, &'a Pool);

impl Region for Pooled<'_> {
    fn input_width(&self) -> usize {
        self.0.input_width()
    }
    fn output_width(&self) -> usize {
        self.0.output_width()
    }
    fn run(&self, input: &[f32], output: &mut [f32]) -> Result<Timing> {
        match self.1 {
            Some(pool) => pool.install(|| self.0.run(input, output)),
            None => self.0.run(input, output),
        }
    }
}

struct Inner {
    precision: Precision,
    threads: usize,
    /// CPU만 쓸 때의 풀과 GPU와 함께 쓸 때의 풀.
    alone: Pool,
    shared: Pool,
    #[cfg(feature = "gpu")]
    budget: usize,
    #[cfg(feature = "gpu")]
    gpu: Option<Arc<Gpu>>,
    #[cfg(feature = "gpu")]
    reports: Vec<ProbeReport>,
    profile_file: Option<PathBuf>,
    profiles: Mutex<BTreeMap<String, State>>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("precision", &self.0.precision)
            .field("gpu", &self.gpu_name())
            .finish_non_exhaustive()
    }
}

/// 구조와 형상이 같은 묶음들이 함께 쓰는 성능 상태.
type State = Arc<Mutex<Planner>>;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Default for Engine {
    fn default() -> Self {
        Self::builder().build()
    }
}

impl Engine {
    pub fn builder() -> EngineBuilder {
        EngineBuilder {
            precision: Precision::default(),
            cache_dir: store::default_dir(),
            threads: std::thread::available_parallelism().map_or(1, usize::from),
            #[cfg(feature = "gpu")]
            gpu: GpuSettings {
                enabled: true,
                budget: usize::MAX,
                probe: probe::Settings {
                    backends: Backend::defaults(),
                    program: None,
                    timeout: Duration::from_secs(60),
                },
            },
        }
    }

    /// 쓰고 있는 GPU의 이름. CPU만 쓰면 `None`이다.
    pub fn gpu_name(&self) -> Option<&str> {
        #[cfg(feature = "gpu")]
        return self.0.gpu.as_ref().map(|g| g.info.name.as_str());
        #[cfg(not(feature = "gpu"))]
        None
    }

    /// 백엔드마다 시험한 결과와 쓰지 않는 이유.
    #[cfg(feature = "gpu")]
    pub fn probe_reports(&self) -> &[ProbeReport] {
        &self.0.reports
    }

    /// 프로그램을 장치별 실행 코드로 바꾼다.
    ///
    /// GPU가 있으면 가중치 사본을 올리고, 같은 구조를 처음 보면 두 장치의 속도를 잰다.
    /// GPU에 올릴 수 없는 프로그램은 CPU로만 실행하며 이유는 [`Kernel::gpu_error`]에 남는다.
    pub fn compile(&self, program: &Program) -> Result<Kernel> {
        let cpu = CpuRegion::new(program.lower(), self.0.precision);
        #[cfg(feature = "gpu")]
        let (gpu, gpu_error) = match &self.0.gpu {
            None => (None, Some(Error::Unsupported("no usable GPU".into()))),
            Some(g) => match GpuRegion::new(g, program.lower(), self.0.budget) {
                Ok(r) => (Some(Box::new(r) as Box<dyn Region>), None),
                Err(e) => (None, Some(e)),
            },
        };
        #[cfg(not(feature = "gpu"))]
        let (gpu, gpu_error) = (
            None::<Box<dyn Region>>,
            Some(Error::Unsupported("built without the gpu feature".into())),
        );
        let mut kernel = Kernel {
            engine: self.clone(),
            cpu,
            gpu,
            gpu_error,
            state: None,
            failures: AtomicU32::new(0),
        };
        #[cfg(feature = "gpu")]
        if let (Some(region), Some(gpu)) = (&kernel.gpu, &self.0.gpu) {
            let key = format!(
                "{:016x} {:?} {} | {} {}",
                program.signature(),
                self.0.precision,
                self.0.threads,
                store::line(&format!("{} {}", gpu.info.name, gpu.info.driver_info)),
                env!("CARGO_PKG_VERSION"),
            );
            let known = lock(&self.0.profiles).get(&key).cloned();
            kernel.state = match known {
                Some(s) => Some(s),
                // 재다가 GPU가 실패하면 이 묶음은 CPU로만 실행한다.
                None => match self.profile(&key, &Pooled(&kernel.cpu, &self.0.alone), &**region) {
                    Ok(p) => Some(self.remember(key, p)),
                    Err(e) => {
                        kernel.gpu_error = Some(e);
                        kernel.gpu = None;
                        None
                    }
                },
            };
        }
        Ok(kernel)
    }

    #[cfg(feature = "gpu")]
    fn profile(&self, key: &str, cpu: &dyn Region, gpu: &dyn Region) -> Result<Profile> {
        let stored = self.0.profile_file.as_deref().map(store::read);
        if let Some(p) = stored.and_then(|s| Profile::decode(s.get(key)?)) {
            return Ok(p);
        }
        // 첫 실행에는 버퍼를 만드는 시간이 섞이므로 버린다.
        Ok(Profile::new(measure(cpu)?, measure(gpu)?))
    }

    #[cfg(feature = "gpu")]
    fn remember(&self, key: String, profile: Profile) -> State {
        if let Some(file) = &self.0.profile_file {
            store::merge(file, &BTreeMap::from([(key.clone(), profile.encode())]));
        }
        let mut all = lock(&self.0.profiles);
        all.entry(key)
            .or_insert_with(|| Arc::new(Mutex::new(Planner::new(profile))))
            .clone()
    }
}

impl Drop for Inner {
    /// 실행하며 고친 값을 다음 프로세스가 이어 쓰게 한다.
    fn drop(&mut self) {
        let Some(file) = &self.profile_file else {
            return;
        };
        let learned: BTreeMap<String, String> = lock(&self.profiles)
            .iter()
            .map(|(k, s)| (k.clone(), lock(s)))
            .filter(|(_, s)| s.runs > 0)
            .map(|(k, s)| (k, s.profile.encode()))
            .collect();
        if !learned.is_empty() {
            store::merge(file, &learned);
        }
    }
}

#[cfg(feature = "gpu")]
fn measure(region: &dyn Region) -> Result<Line> {
    let mut points = [(0, 0.0); 2];
    for (point, rows) in points.iter_mut().zip(CALIBRATE).rev() {
        let input: Vec<f32> = (0..rows * region.input_width())
            .map(|i| (i % 251) as f32 / 125.0 - 1.0)
            .collect();
        let mut output = vec![0.0; rows * region.output_width()];
        region.run(&input, &mut output)?;
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let start = Instant::now();
            region.run(&input, &mut output)?;
            best = best.min(start.elapsed().as_secs_f64());
        }
        *point = (rows, best);
    }
    Ok(Line::through(points[0], points[1]))
}

/// 컴파일한 프로그램. 여러 스레드에서 함께 부를 수 있다.
pub struct Kernel {
    /// 풀과 장치가 커널보다 먼저 사라지지 않게 한다.
    engine: Engine,
    cpu: CpuRegion,
    gpu: Option<Box<dyn Region>>,
    gpu_error: Option<Error>,
    state: Option<State>,
    /// 잇달아 복구한 횟수.
    failures: AtomicU32,
}

impl std::fmt::Debug for Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kernel")
            .field("input_width", &self.input_width())
            .field("output_width", &self.output_width())
            .field("gpu_error", &self.gpu_error)
            .finish_non_exhaustive()
    }
}

impl Kernel {
    /// 행 우선 `input`을 계산해 `output`을 채운다. 행 수는 길이에서 정해진다.
    pub fn run(&self, input: &[f32], output: &mut [f32]) -> Result<Report> {
        self.run_with(Policy::Auto, input, output)
    }

    pub fn run_with(&self, policy: Policy, input: &[f32], output: &mut [f32]) -> Result<Report> {
        let rows = input.len() / self.cpu.input_width();
        let gpu_rows = match policy {
            Policy::Cpu => 0,
            Policy::Auto => self.next_split(rows),
            Policy::Split(share) => split_rows(rows, share)?,
            Policy::Gpu => {
                let start = Instant::now();
                let gpu = self.gpu.as_ref().ok_or_else(|| {
                    self.gpu_error
                        .clone()
                        .unwrap_or(Error::Unsupported("no usable GPU".into()))
                })?;
                let gpu = gpu.run(input, output)?;
                let outcome = Outcome::AsPlanned {
                    cpu: Timing::default(),
                    gpu,
                };
                return Ok(Report {
                    rows,
                    gpu_rows: rows,
                    elapsed: start.elapsed(),
                    outcome,
                });
            }
        };
        let start = Instant::now();
        let inner = &self.engine.0;
        let alone = Pooled(&self.cpu, &inner.alone);
        let (gpu_rows, outcome) = match &self.gpu {
            Some(gpu) if gpu_rows > 0 => (
                gpu_rows,
                run_split(
                    &Pooled(&self.cpu, &inner.shared),
                    &**gpu,
                    gpu_rows,
                    input,
                    output,
                )?,
            ),
            _ => (
                0,
                Outcome::AsPlanned {
                    cpu: alone.run(input, output)?,
                    gpu: Timing::default(),
                },
            ),
        };
        let elapsed = start.elapsed();
        match &outcome {
            Outcome::Recovered { .. } => {
                self.failures.fetch_add(1, Ordering::Relaxed);
            }
            Outcome::AsPlanned { .. } if gpu_rows > 0 => self.failures.store(0, Ordering::Relaxed),
            Outcome::AsPlanned { .. } => {}
        }
        if let (Policy::Auto, Some(state), Outcome::AsPlanned { cpu, gpu }) =
            (policy, &self.state, &outcome)
            && rows > 0
        {
            lock(state).profile.observe(Sample {
                rows,
                gpu_rows,
                cpu: cpu.total().as_secs_f64(),
                gpu: gpu.total().as_secs_f64(),
                elapsed: elapsed.as_secs_f64(),
            });
        }
        Ok(Report {
            rows,
            gpu_rows,
            elapsed,
            outcome,
        })
    }

    /// [`Policy::Auto`]가 지금 이 행 수에서 GPU에 맡길 행 수.
    pub fn planned_gpu_rows(&self, rows: usize) -> usize {
        self.state
            .as_ref()
            .map_or(0, |s| lock(s).profile.choose(rows).gpu_rows)
    }

    fn next_split(&self, rows: usize) -> usize {
        let Some(state) = &self.state else { return 0 };
        if self.failures.load(Ordering::Relaxed) >= GIVE_UP {
            return 0;
        }
        lock(state).next(rows)
    }

    /// GPU를 쓰지 못하는 이유. 쓸 수 있으면 `None`이다.
    pub fn gpu_error(&self) -> Option<&Error> {
        self.gpu_error.as_ref()
    }

    pub fn input_width(&self) -> usize {
        self.cpu.input_width()
    }
    pub fn output_width(&self) -> usize {
        self.cpu.output_width()
    }
}

/// 비율을 타일 경계에 맞춘 행 수로 바꾼다.
fn split_rows(rows: usize, share: f32) -> Result<usize> {
    if !(0.0..=1.0).contains(&share) {
        return Err(Error::Shape(format!(
            "the GPU share must be between 0 and 1, got {share}"
        )));
    }
    #[cfg(not(feature = "gpu"))]
    const TILE: usize = crate::cost::STEP;
    if share == 1.0 {
        return Ok(rows);
    }
    Ok((rows as f64 * f64::from(share)) as usize / TILE * TILE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gpu")]
    #[test]
    fn auto_stops_calling_a_gpu_that_keeps_failing() {
        struct Broken(Arc<AtomicU32>);
        impl Region for Broken {
            fn input_width(&self) -> usize {
                1
            }
            fn output_width(&self) -> usize {
                1
            }
            fn run(&self, _: &[f32], output: &mut [f32]) -> Result<Timing> {
                output.fill(f32::NAN);
                self.0.fetch_add(1, Ordering::Relaxed);
                Err(Error::DeviceLost("injected".into()))
            }
        }
        let engine = Engine::builder().cpu_only().cache_dir(None).build();
        let program = Program::matmul(&crate::Weight::from_f32(1, 1, &[2.0]).unwrap()).unwrap();
        let mut kernel = engine.compile(&program).unwrap();
        let calls = Arc::new(AtomicU32::new(0));
        kernel.gpu = Some(Box::new(Broken(calls.clone())));
        let even = Line {
            fixed: 0.0,
            per_row: 1.0,
        };
        kernel.state = Some(Arc::new(Mutex::new(Planner::new(Profile::new(even, even)))));
        for _ in 0..10 {
            let mut out = [0.0; 64];
            kernel.run(&[1.5; 64], &mut out).unwrap();
            assert_eq!(out, [3.0; 64]);
        }
        assert_eq!(calls.load(Ordering::Relaxed), GIVE_UP);
    }

    #[test]
    fn shares_round_down_to_whole_tiles() {
        assert_eq!(split_rows(512, 0.6).unwrap(), 304);
        assert_eq!(split_rows(15, 0.9).unwrap(), 0);
        assert_eq!(split_rows(17, 1.0).unwrap(), 17);
        assert!(split_rows(10, f32::NAN).is_err());
        assert!(split_rows(10, 1.1).is_err());
    }
}
