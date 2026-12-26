//! WGSL 생성.
//!
//! GPU 안의 값은 모두 `[열][행 4개 묶음]`으로 전치해 둔다. 타일 하나가 행 16개를 연속으로 읽는다.
//!
//! 반복 횟수를 일부러 유니폼에서 읽는다. 상수로 적으면 Windows 기본 컴파일러(FXC)가 반복문을
//! 모두 펼치느라 컴파일이 몇 분이 지나도 끝나지 않는다. 결과도 전치 배치로 곧장 써서 배열을
//! 동적 번호로 읽는 코드를 만들지 않는다. 그 코드도 FXC를 멈추게 한다.

use crate::program::{Binary, Instr, Leaf, Unary};
use crate::weight::Format;
use std::fmt::Write;

/// 행렬 곱 작업 묶음의 스레드 수.
pub const THREADS: usize = 128;
/// 스레드 하나가 맡는 출력 수.
const COLUMNS: usize = 2;
/// 작업 묶음 하나가 맡는 출력 수.
pub const GROUP_OUTPUTS: usize = THREADS * COLUMNS;
/// 원소별 셰이더의 스레드 수.
pub const MAP_THREADS: usize = 256;

const PARAMS: &str =
    "struct P { m: u32, mp4: u32, n: u32, k: u32, kb: u32, c4: u32, c8: u32, eps: f32 }\n";

/// 가중치 블록 하나의 32비트 낱말 수.
pub fn block_words(format: Format) -> usize {
    match format {
        Format::F32 => 256,
        Format::Q4K => 36,
        // 210바이트에 2바이트를 덧붙여 낱말 경계에 맞춘다.
        Format::Q6K => 53,
    }
}

pub fn matmul(format: Format) -> String {
    let mut s = String::from(PARAMS);
    let words = block_words(format);
    s += "@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> c: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> t: array<vec4<f32>, 1024>;
";
    if format == Format::Q4K {
        // 묶음 번호 `2 * half + odd`에서 이동량을 구하면 안 된다. `8 * ((2 * half + 1) & 3)`을
        // 최적화한 FXC 코드가 24 대신 8을 낸다(Intel 30.0.100.9836에서 확인).
        s += "fn scale_min(half: u32, s: u32, h: vec4<u32>) -> vec2<f32> {
  let d = unpack2x16float(h.x);
  let x = (h.y >> s) & 255u; let y = (h.z >> s) & 255u; let z = (h.w >> s) & 255u;
  let low = vec2<u32>(x & 63u, y & 63u);
  let high = vec2<u32>((z & 15u) | ((x >> 6u) << 4u), (z >> 4u) | ((y >> 6u) << 4u));
  return d * vec2<f32>(select(high, low, half < 2u));
}
";
    }
    s += "fn bytes(x: u32, s: u32, mask: u32) -> vec4<u32> {
  return (vec4<u32>(x, x >> 8u, x >> 16u, x >> 24u) >> vec4<u32>(s)) & vec4<u32>(mask);
}
";
    let _ = writeln!(
        s,
        "@compute @workgroup_size({THREADS})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {{"
    );
    for i in 0..COLUMNS {
        let _ = writeln!(
            s,
            "  let o{i} = g.x * {GROUP_OUTPUTS}u + l + {}u; let n{i} = min(o{i}, p.n - 1u);",
            i * THREADS
        );
        for q in 0..4 {
            let _ = writeln!(s, "  var s{i}{q} = vec4<f32>(0.0);");
        }
    }
    let _ = writeln!(
        s,
        "  for (var b = 0u; b < p.kb; b++) {{
    for (var e = l; e < p.c4 * 256u; e += {THREADS}u) {{
      let k = b * 256u + e / 4u;
      if (k < p.k) {{ t[e] = a[k * p.mp4 + g.y * 4u + e % 4u]; }} else {{ t[e] = vec4<f32>(0.0); }}
    }}
    workgroupBarrier();"
    );
    for i in 0..COLUMNS {
        let _ = writeln!(s, "    let b{i} = (n{i} * p.kb + b) * {words}u;");
    }
    // 원소 네 개짜리 가중치 `v`를 타일의 `at`번째부터 네 줄에 곱해 더한다.
    let accumulate = |s: &mut String, pairs: &[(&str, &str)]| {
        for (y, axis) in ["x", "y", "z", "w"].iter().enumerate() {
            for q in 0..4 {
                *s += "        {";
                for (at, _) in pairs {
                    let _ = write!(s, " let t{at} = t[({at} + {y}u) * 4u + {q}u];");
                }
                for i in 0..COLUMNS {
                    let sum: Vec<String> = pairs
                        .iter()
                        .map(|(at, v)| format!("t{at} * {v}{i}.{axis}"))
                        .collect();
                    let _ = write!(s, " s{i}{q} += {};", sum.join(" + "));
                }
                *s += " }\n";
            }
        }
    };
    match format {
        Format::Q4K => {
            for i in 0..COLUMNS {
                let _ = writeln!(
                    s,
                    "    let h{i} = vec4<u32>(w[b{i}], w[b{i} + 1u], w[b{i} + 2u], w[b{i} + 3u]);"
                );
            }
            s += "    for (var j = 0u; j < p.c4; j++) {\n      let shift = select(0u, 16u, j == 1u || j == 3u);\n";
            for i in 0..COLUMNS {
                let _ = writeln!(
                    s,
                    "      let x{i} = scale_min(j, shift, h{i}); let y{i} = scale_min(j, shift + 8u, h{i});"
                );
            }
            s += "      for (var r = 0u; r < p.c8; r++) {\n        let e = j * 64u + r * 4u; let f = e + 32u;\n";
            for i in 0..COLUMNS {
                let _ = writeln!(
                    s,
                    "        let q{i} = w[b{i} + 4u + j * 8u + r];
        let u{i} = x{i}.x * vec4<f32>(bytes(q{i}, 0u, 15u)) - x{i}.y;
        let v{i} = y{i}.x * vec4<f32>(bytes(q{i}, 4u, 15u)) - y{i}.y;"
                );
            }
            accumulate(&mut s, &[("e", "u"), ("f", "v")]);
            s += "      }\n    }\n";
        }
        Format::Q6K => {
            for i in 0..COLUMNS {
                let _ = writeln!(s, "    let d{i} = unpack2x16float(w[b{i} + 52u]).x;");
            }
            s += "    for (var j = 0u; j < p.c4 / 2u; j++) {
      for (var r = 0u; r < p.c8; r++) {
        let e = j * 128u + r * 4u; let f = e + 32u; let g1 = e + 64u; let h1 = e + 96u; let z = e / 16u;\n";
            for i in 0..COLUMNS {
                let _ = writeln!(
                    s,
                    "        let l{i} = w[b{i} + j * 16u + r]; let m{i} = w[b{i} + j * 16u + 8u + r]; let hi{i} = w[b{i} + 32u + j * 8u + r];"
                );
                for (name, low, shift, high, offset) in [
                    ("u", "l", 0, 0, 0),
                    ("v", "m", 0, 2, 2),
                    ("x", "l", 4, 4, 4),
                    ("y", "m", 4, 6, 6),
                ] {
                    let _ = writeln!(
                        s,
                        "        let {name}s{i} = z + {offset}u; let {name}c{i} = f32(extractBits(bitcast<i32>(w[b{i} + 48u + {name}s{i} / 4u]), 8u * ({name}s{i} % 4u), 8u)) * d{i};
        let {name}{i} = {name}c{i} * (vec4<f32>(bytes({low}{i}, {shift}u, 15u) | (bytes(hi{i}, {high}u, 3u) << vec4<u32>(4u))) - 32.0);"
                    );
                }
            }
            accumulate(&mut s, &[("e", "u"), ("f", "v"), ("g1", "x"), ("h1", "y")]);
            s += "      }\n    }\n";
        }
        Format::F32 => {
            s += "    for (var j = 0u; j < p.c8 * 8u; j++) {\n        let e = j * 4u;\n";
            for i in 0..COLUMNS {
                let _ = writeln!(
                    s,
                    "        let u{i} = bitcast<vec4<f32>>(vec4<u32>(w[b{i} + e], w[b{i} + e + 1u], w[b{i} + e + 2u], w[b{i} + e + 3u]));"
                );
            }
            accumulate(&mut s, &[("e", "u")]);
            s += "    }\n";
        }
    }
    s += "    workgroupBarrier();\n  }\n";
    for i in 0..COLUMNS {
        let _ = write!(s, "  if (o{i} < p.n) {{ let o = o{i} * p.mp4 + g.y * 4u;");
        for q in 0..4 {
            let _ = write!(s, " c[o + {q}u] = s{i}{q};");
        }
        s += " }\n";
    }
    s += "}\n";
    s
}

/// 호출자의 행 우선 입력을 전치 배치로 바꾼다. 남는 행은 0으로 채운다.
pub fn import() -> String {
    format!(
        "{PARAMS}@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: P;
fn at(r: u32, e: u32) -> f32 {{ if (r < p.m) {{ return x[r * p.n + e]; }} return 0.0; }}
{}
  if (i < p.n * p.mp4) {{ let e = i / p.mp4; let r = (i % p.mp4) * 4u;
    o[i] = vec4<f32>(at(r, e), at(r + 1u, e), at(r + 2u, e), at(r + 3u, e)); }}
}}\n",
        map_entry()
    )
}

/// 전치 배치를 행 우선으로 되돌린다.
pub fn export() -> String {
    format!(
        "{PARAMS}@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
{}
  if (i < p.n * p.mp4) {{ let e = i / p.mp4; let r = (i % p.mp4) * 4u; let v = x[i];
    if (r < p.m) {{ o[r * p.n + e] = v.x; }}
    if (r + 1u < p.m) {{ o[(r + 1u) * p.n + e] = v.y; }}
    if (r + 2u < p.m) {{ o[(r + 2u) * p.n + e] = v.z; }}
    if (r + 3u < p.m) {{ o[(r + 3u) * p.n + e] = v.w; }} }}
}}\n",
        map_entry()
    )
}

fn map_entry() -> String {
    format!(
        "@compute @workgroup_size({MAP_THREADS})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {{
  let i = (g.y * 65535u + g.x) * {MAP_THREADS}u + l;"
    )
}

/// 작업 묶음 하나가 행 네 개를 맡아 열 방향으로 더한다.
pub fn rms_norm() -> String {
    format!(
        "{PARAMS}@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> part: array<vec4<f32>, 64>;
var<workgroup> scale: vec4<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {{
  var s = vec4<f32>(0.0);
  for (var e = l; e < p.n; e += 64u) {{ let v = x[e * p.mp4 + g.x]; s += v * v; }}
  part[l] = s;
  workgroupBarrier();
  if (l == 0u) {{
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < p.c8 * 8u; i++) {{ sum += part[i]; }}
    scale = 1.0 / sqrt(sum / f32(p.n) + p.eps);
  }}
  workgroupBarrier();
  for (var e = l; e < p.n; e += 64u) {{ o[e * p.mp4 + g.x] = x[e * p.mp4 + g.x] * scale; }}
}}\n"
    )
}

/// 이어진 원소별 연산을 셰이더 하나로 만든다. 상수는 열마다 값 하나인 버퍼로 읽는다.
pub fn map(leaves: &[Leaf], code: &[Instr]) -> String {
    let mut s = String::from(PARAMS);
    let mut loads = String::new();
    for (i, leaf) in leaves.iter().enumerate() {
        let (ty, load) = match leaf {
            Leaf::Value(_) => ("vec4<f32>", format!("x{i}[i]")),
            Leaf::Constant(_) => ("f32", format!("vec4<f32>(x{i}[i / p.mp4])")),
        };
        let _ = writeln!(
            s,
            "@group(0) @binding({i}) var<storage, read> x{i}: array<{ty}>;"
        );
        let _ = writeln!(loads, "    let v{i} = {load};");
    }
    let n = leaves.len();
    let _ = writeln!(
        s,
        "@group(0) @binding({n}) var<storage, read_write> o: array<vec4<f32>>;"
    );
    let _ = writeln!(s, "@group(0) @binding({}) var<uniform> p: P;", n + 1);
    s += "fn sigmoid(x: vec4<f32>) -> vec4<f32> {
  let e = exp(-min(abs(x), vec4<f32>(87.0)));
  return select(e, vec4<f32>(1.0), x >= vec4<f32>(0.0)) / (1.0 + e);
}
fn tanh4(x: vec4<f32>) -> vec4<f32> {
  let e = exp(-2.0 * min(abs(x), vec4<f32>(40.0)));
  let small = abs(x) * (1.0 - x * x / 3.0);
  return sign(x) * select((1.0 - e) / (1.0 + e), small, abs(x) < vec4<f32>(0.05));
}
";
    s += &map_entry();
    s += "\n  if (i < p.n * p.mp4) {\n";
    s += &loads;
    let mut stack: Vec<String> = vec![];
    for (at, instr) in code.iter().enumerate() {
        let value = match *instr {
            Instr::Leaf(i) => {
                stack.push(format!("v{i}"));
                continue;
            }
            Instr::Unary(op) => {
                let x = stack.pop().expect("lowering keeps the stack balanced");
                match op {
                    Unary::Silu => format!("{x} * sigmoid({x})"),
                    Unary::GeluTanh => {
                        format!(
                            "0.5 * {x} * (1.0 + tanh4(0.7978846 * ({x} + 0.044715 * {x} * {x} * {x})))"
                        )
                    }
                    Unary::Relu => format!("max({x}, vec4<f32>(0.0))"),
                    Unary::Sigmoid => format!("sigmoid({x})"),
                    Unary::Tanh => format!("tanh4({x})"),
                    Unary::Exp => format!("exp(clamp({x}, vec4<f32>(-87.0), vec4<f32>(88.0)))"),
                    Unary::Abs => format!("abs({x})"),
                    Unary::Square => format!("{x} * {x}"),
                    Unary::Scale(v) => format!("{x} * bitcast<f32>({}u)", v.to_bits()),
                    Unary::Offset(v) => format!("{x} + bitcast<f32>({}u)", v.to_bits()),
                }
            }
            Instr::Binary(op) => {
                let b = stack.pop().expect("lowering keeps the stack balanced");
                let a = stack.pop().expect("lowering keeps the stack balanced");
                match op {
                    Binary::Add => format!("{a} + {b}"),
                    Binary::Sub => format!("{a} - {b}"),
                    Binary::Mul => format!("{a} * {b}"),
                    Binary::Min => format!("min({a}, {b})"),
                    Binary::Max => format!("max({a}, {b})"),
                }
            }
        };
        let _ = writeln!(s, "    let r{at} = {value};");
        stack.push(format!("r{at}"));
    }
    let _ = writeln!(
        s,
        "    o[i] = {};\n  }}\n}}",
        stack.pop().expect("one value remains")
    );
    s
}
