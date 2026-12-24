//! Single-worker FP64 Lloyd k-means using only the Rust standard library.
use std::{env, error::Error, fs, process, time::Instant};

struct Problem {
    n: usize,
    d: usize,
    k: usize,
    points: Vec<f64>,
    initial: Vec<f64>,
}

fn load(path: &str) -> Result<Problem, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() < 12 {
        return Err("truncated k-means fixture".into());
    }
    let (header, body) = bytes.split_at(12);
    let mut shape = [0usize; 3];
    for (size, raw) in shape.iter_mut().zip(header.chunks_exact(4)) {
        *size = usize::try_from(i32::from_le_bytes(raw.try_into()?))?;
    }
    let [n, d, k] = shape;
    if n == 0 || d == 0 || k == 0 || d % 4 != 0 || body.len() != (n + k) * d * 8 {
        return Err("invalid k-means fixture".into());
    }
    let mut points = body
        .chunks_exact(8)
        .map(|raw| Ok(f64::from_le_bytes(raw.try_into()?)))
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let initial = points.split_off(n * d);
    Ok(Problem { n, d, k, points, initial })
}

#[inline(always)]
fn scalar_distance(a: &[f64], b: &[f64]) -> f64 {
    let mut total = 0.0;
    for (x, y) in a.iter().zip(b) {
        let delta = x - y;
        total += delta * delta;
    }
    total
}

/// Four independent accumulators in portable Rust. The final reduction matches the Go unrolled and
/// Mojo SIMD drivers. Vectorisation is left to the compiler.
#[inline(always)]
fn unrolled_distance(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0.0; 4];
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for lane in 0..4 {
            let delta = x[lane] - y[lane];
            lanes[lane] += delta * delta;
        }
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

/// Explicit accumulators in NEON registers of two lanes each, reduced in the same order as the Mojo
/// SIMD driver. The caller checks that the feature count is a multiple of the lane count.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn simd_distance<const REGISTERS: usize>(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::aarch64::*;
    // SAFETY: NEON is part of the aarch64 baseline, and each load reads two values inside a chunk
    // of two values per register.
    unsafe {
        let mut totals = [vdupq_n_f64(0.0); REGISTERS];
        for (x, y) in a.chunks_exact(2 * REGISTERS).zip(b.chunks_exact(2 * REGISTERS)) {
            for (r, total) in totals.iter_mut().enumerate() {
                let delta = vsubq_f64(vld1q_f64(x.as_ptr().add(2 * r)), vld1q_f64(y.as_ptr().add(2 * r)));
                *total = vaddq_f64(*total, vmulq_f64(delta, delta));
            }
        }
        let mut half = REGISTERS / 2;
        while half > 1 {
            for r in 0..half {
                totals[r] = vaddq_f64(totals[r], totals[r + half]);
            }
            half /= 2;
        }
        vaddvq_f64(totals[0]) + vaddvq_f64(totals[1])
    }
}

const SCALAR: u8 = 0;
const UNROLLED: u8 = 1;
#[cfg(target_arch = "aarch64")]
const SIMD: u8 = 2;
#[cfg(target_arch = "aarch64")]
const SIMD8: u8 = 3;
#[cfg(target_arch = "aarch64")]
const SIMD16: u8 = 4;

fn train<const MODE: u8>(p: &Problem, iterations: usize) -> (u128, Vec<f64>, Vec<i32>) {
    let mut centers = p.initial.clone();
    let mut labels = vec![0i32; p.n];
    let start = Instant::now();
    for _ in 0..iterations {
        let mut sums = vec![0.0; p.k * p.d];
        let mut counts = vec![0usize; p.k];
        for (point, label) in p.points.chunks_exact(p.d).zip(&mut labels) {
            let (mut best, mut closest) = (0, f64::INFINITY);
            for (j, center) in centers.chunks_exact(p.d).enumerate() {
                let distance = match MODE {
                    #[cfg(target_arch = "aarch64")]
                    SIMD => simd_distance::<2>(point, center),
                    #[cfg(target_arch = "aarch64")]
                    SIMD8 => simd_distance::<4>(point, center),
                    #[cfg(target_arch = "aarch64")]
                    SIMD16 => simd_distance::<8>(point, center),
                    UNROLLED => unrolled_distance(point, center),
                    _ => scalar_distance(point, center),
                };
                if distance < closest {
                    (best, closest) = (j, distance);
                }
            }
            *label = best as i32;
            counts[best] += 1;
            for (sum, value) in sums[best * p.d..][..p.d].iter_mut().zip(point) {
                *sum += value;
            }
        }
        for ((center, sum), &count) in
            centers.chunks_exact_mut(p.d).zip(sums.chunks_exact(p.d)).zip(&counts)
        {
            if count > 0 {
                for (value, total) in center.iter_mut().zip(sum) {
                    *value = total / count as f64;
                }
            }
        }
    }
    (start.elapsed().as_nanos(), centers, labels)
}

fn run<const MODE: u8>(p: &Problem, iterations: usize, warmup: usize) -> (u128, Vec<f64>, Vec<i32>) {
    std::hint::black_box(train::<MODE>(p, warmup));
    train::<MODE>(p, iterations)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 6 {
        eprintln!("usage: kmeans-rust fixture state iterations warmup scalar|unroll|simd|simd8|simd16");
        process::exit(1);
    }
    let p = load(&args[1])?;
    let (iterations, warmup): (usize, usize) = (args[3].parse()?, args[4].parse()?);
    if iterations < 1 {
        return Err("invalid iteration count".into());
    }
    let (elapsed, centers, labels) = match args[5].as_str() {
        "scalar" => run::<SCALAR>(&p, iterations, warmup),
        "unroll" => run::<UNROLLED>(&p, iterations, warmup),
        #[cfg(target_arch = "aarch64")]
        "simd" => run::<SIMD>(&p, iterations, warmup),
        #[cfg(target_arch = "aarch64")]
        "simd8" if p.d % 8 == 0 => run::<SIMD8>(&p, iterations, warmup),
        #[cfg(target_arch = "aarch64")]
        "simd16" if p.d % 16 == 0 => run::<SIMD16>(&p, iterations, warmup),
        _ => return Err("unknown distance mode or unsupported feature count".into()),
    };
    let mut state = Vec::with_capacity(centers.len() * 8 + labels.len() * 4);
    state.extend(centers.iter().flat_map(|value| value.to_le_bytes()));
    state.extend(labels.iter().flat_map(|value| value.to_le_bytes()));
    fs::write(&args[2], state)?;
    println!("{{\"elapsed_ns\": {elapsed}}}");
    Ok(())
}
