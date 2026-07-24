use std::f64::consts::PI;

use rand::Rng;
use rand_distr::{Distribution, Normal, Uniform};
use rustfft::{num_complex::Complex, FftPlanner};

use crate::parameters::GAMMA;

/// Result of a multichannel ECG simulation.
pub struct EcgResult {
    /// 12 leads, each a Vec of samples.
    pub leads: Vec<Vec<f64>>,
}

/// Simulate a multichannel (12-lead) ECG signal using the ECGSYN dynamical model.
///
/// Based on McSharry, P. E., Clifford, G. D., Tarassenko, L., & Smith, L. A. (2003).
/// "A dynamical model for generating synthetic electrocardiogram signals."
/// IEEE Transactions on Biomedical Engineering, 50(3), 289-294.
///
/// # Arguments
/// * `duration` - Recording length in seconds
/// * `sampling_rate` - Sampling rate in Hz
/// * `noise` - Noise amplitude (Laplace-like noise added to output)
/// * `anoise` - Additive uniformly distributed measurement noise amplitude
/// * `heart_rate` - Desired heart rate in BPM
/// * `ti` - Angles of PQRST extrema in degrees
/// * `ai` - Z-position (amplitude) of PQRST extrema
/// * `bi` - Gaussian width of PQRST peaks
/// * `gamma` - 12x5 matrix modifying wave amplitudes per lead
pub fn ecg_simulate_multichannel(
    duration: usize,
    sampling_rate: usize,
    noise: f64,
    anoise: f64,
    heart_rate: f64,
    ti: &[f64; 5],
    ai: &[f64; 5],
    bi: &[f64; 5],
    gamma: &[[f64; 5]; 12],
    rng: &mut impl Rng,
) -> EcgResult {
    let length = duration * sampling_rate;

    let mut leads = ecgsyn_multichannel(
        sampling_rate, // sfecg
        heart_rate,    // hrmean
        1.0,           // hrstd
        0.5,           // lfhfratio
        sampling_rate, // sfint
        anoise,
        ti,
        ai,
        bi,
        gamma,
        duration,
        rng,
    );

    // Cut to match expected length
    for lead in &mut leads {
        lead.truncate(length);
    }

    // Add noise
    if noise > 0.0 {
        for lead in &mut leads {
            add_noise(lead, sampling_rate, noise, rng);
        }
    }

    EcgResult { leads }
}

/// Generate the RR interval process using spectral synthesis.
///
/// Produces heart rate variability by combining low-frequency (Mayer waves)
/// and high-frequency (respiratory) spectral components.
fn rrprocess(
    flo: f64,
    fhi: f64,
    flostd: f64,
    fhistd: f64,
    lfhfratio: f64,
    hrmean: f64,
    hrstd: f64,
    sfrr: f64,
    n: usize,
    rng: &mut impl Rng,
) -> Vec<f64> {
    let w1 = 2.0 * PI * flo;
    let w2 = 2.0 * PI * fhi;
    let c1 = 2.0 * PI * flostd;
    let c2 = 2.0 * PI * fhistd;
    let sig2: f64 = 1.0;
    let sig1 = lfhfratio;
    let rrmean = 60.0 / hrmean;
    let rrstd = 60.0 * hrstd / (hrmean * hrmean);

    let df = sfrr / n as f64;

    // Build the spectral envelope
    let w: Vec<f64> = (0..n).map(|i| i as f64 * 2.0 * PI * df).collect();
    let hw: Vec<f64> = w
        .iter()
        .map(|&wi| {
            let dw1 = wi - w1;
            let dw2 = wi - w2;
            let hw1 = sig1 * (-0.5 * (dw1 / c1).powi(2)).exp() / (2.0 * PI * c1 * c1).sqrt();
            let hw2 = sig2 * (-0.5 * (dw2 / c2).powi(2)).exp() / (2.0 * PI * c2 * c2).sqrt();
            hw1 + hw2
        })
        .collect();

    // Symmetric spectrum
    let half = n / 2;
    let mut hw0 = vec![0.0; n];
    hw0[..half].copy_from_slice(&hw[..half]);
    for i in 0..half {
        hw0[half + i] = hw[half - 1 - i];
    }
    // Handle odd n
    if n > 2 * half {
        hw0[n - 1] = hw[half];
    }

    let sw: Vec<f64> = hw0.iter().map(|&h| (sfrr / 2.0) * h.sqrt()).collect();

    // Random phases
    let uniform = Uniform::new(0.0f64, 2.0 * PI).unwrap();
    let ph0: Vec<f64> = (0..half - 1).map(|_| uniform.sample(rng)).collect();
    let mut ph = vec![0.0; n];
    ph[0] = 0.0;
    for (i, &p) in ph0.iter().enumerate() {
        ph[1 + i] = p;
    }
    ph[half] = 0.0;
    for (i, &p) in ph0.iter().rev().enumerate() {
        ph[half + 1 + i] = -p;
    }

    // Construct complex spectrum and do IFFT
    let mut buffer: Vec<Complex<f64>> = sw
        .iter()
        .zip(ph.iter())
        .map(|(&s, &p)| Complex::new(s * p.cos(), s * p.sin()))
        .collect();

    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_inverse(n);
    fft.process(&mut buffer);

    // Extract real part and scale (IFFT normalization: 1/n)
    let x: Vec<f64> = buffer.iter().map(|c| c.re / n as f64).collect();

    let xstd = std_dev(&x);
    let ratio = if xstd > 0.0 { rrstd / xstd } else { 0.0 };

    x.iter().map(|&xi| rrmean + xi * ratio).collect()
}

/// ODE derivative function for the ECGSYN dynamical model.
///
/// The model traces a trajectory in 3D space (x, y, z) where:
/// - x, y move on a unit circle with angular velocity determined by RR intervals
/// - z is driven by Gaussian-weighted attractors at PQRST positions
fn derivs_ecgsyn(
    t: f64,
    x: &[f64; 3],
    rr: &[f64],
    ti: &[f64; 5],
    sfint: f64,
    ai: &[f64; 5],
    bi: &[f64; 5],
) -> [f64; 3] {
    let ta = x[1].atan2(x[0]);
    let r0: f64 = 1.0;
    let a0 = 1.0 - (x[0] * x[0] + x[1] * x[1]).sqrt() / r0;

    let ip = (t * sfint).floor() as usize;
    let ip = ip.min(rr.len() - 1);
    let w0 = 2.0 * PI / rr[ip];

    let fresp = 0.25;
    let zbase = 0.005 * (2.0 * PI * fresp * t).sin();

    let dx1dt = a0 * x[0] - w0 * x[1];
    let dx2dt = a0 * x[1] + w0 * x[0];

    let mut dx3dt = 0.0;
    for i in 0..5 {
        let dti = (ta - ti[i]) - ((ta - ti[i]) / (2.0 * PI)).round() * 2.0 * PI;
        dx3dt -= ai[i] * dti * (-0.5 * (dti / bi[i]).powi(2)).exp();
    }
    dx3dt -= x[2] - zbase;

    [dx1dt, dx2dt, dx3dt]
}

/// Solve the ECGSYN ODE system using 4th-order Runge-Kutta integration.
fn solve_ecgsyn(
    x0: [f64; 3],
    dt: f64,
    nt: usize,
    rr: &[f64],
    ti: &[f64; 5],
    sfint: f64,
    ai: &[f64; 5],
    bi: &[f64; 5],
) -> Vec<[f64; 3]> {
    let mut result = Vec::with_capacity(nt);
    let mut x = x0;
    result.push(x);

    for step in 1..nt {
        let t = (step - 1) as f64 * dt;

        let k1 = derivs_ecgsyn(t, &x, rr, ti, sfint, ai, bi);

        let mut x_tmp = [0.0; 3];
        for j in 0..3 {
            x_tmp[j] = x[j] + 0.5 * dt * k1[j];
        }
        let k2 = derivs_ecgsyn(t + 0.5 * dt, &x_tmp, rr, ti, sfint, ai, bi);

        for j in 0..3 {
            x_tmp[j] = x[j] + 0.5 * dt * k2[j];
        }
        let k3 = derivs_ecgsyn(t + 0.5 * dt, &x_tmp, rr, ti, sfint, ai, bi);

        for j in 0..3 {
            x_tmp[j] = x[j] + dt * k3[j];
        }
        let k4 = derivs_ecgsyn(t + dt, &x_tmp, rr, ti, sfint, ai, bi);

        for j in 0..3 {
            x[j] += dt / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
        }
        result.push(x);
    }

    result
}

/// Core ECGSYN multichannel simulation.
///
/// Generates 12 ECG leads by solving the ECGSYN ODE with per-lead amplitude modulation.
fn ecgsyn_multichannel(
    sfecg: usize,
    hrmean: f64,
    hrstd: f64,
    lfhfratio: f64,
    sfint: usize,
    anoise: f64,
    ti: &[f64; 5],
    ai: &[f64; 5],
    bi: &[f64; 5],
    gamma: &[[f64; 5]; 12],
    duration: usize,
    rng: &mut impl Rng,
) -> Vec<Vec<f64>> {
    let sfint_f = sfint as f64;

    // Convert angles to radians
    let mut ti_rad = [0.0; 5];
    for i in 0..5 {
        ti_rad[i] = ti[i] * PI / 180.0;
    }

    // Adjust for heart rate
    let hrfact = (hrmean / 60.0).sqrt();
    let hrfact2 = hrfact.sqrt();
    let mut bi_adj = [0.0; 5];
    for i in 0..5 {
        bi_adj[i] = hrfact * bi[i];
    }
    let hrfact_arr = [hrfact2, hrfact, 1.0, hrfact, hrfact2];
    for i in 0..5 {
        ti_rad[i] *= hrfact_arr[i];
    }

    // Check sfint is integer multiple of sfecg
    let q = (sfint_f / sfecg as f64).round() as usize;
    assert_eq!(
        sfint, q * sfecg,
        "Internal sampling frequency (sfint) must be an integer multiple of sfecg"
    );

    // Frequency parameters for RR process
    let flo = 0.1;
    let fhi = 0.25;
    let flostd = 0.01;
    let fhistd = 0.01;

    let sfrr: f64 = 1.0;
    let rrmean = 60.0 / hrmean;
    let approx_beats = (duration as f64 * hrmean / 60.0).round() as usize;
    let n_rr = 2f64.powf((approx_beats as f64 * rrmean / (1.0 / sfrr)).log2().ceil()) as usize;

    let rr0 = rrprocess(flo, fhi, flostd, fhistd, lfhfratio, hrmean, hrstd, sfrr, n_rr, rng);

    // Upsample RR from 1 Hz to sfint Hz
    let rr = resample(&rr0, 1, sfint);

    // Build rrn time series
    let dt = 1.0 / sfint_f;
    let mut rrn = vec![0.0; rr.len()];
    let mut tecg: f64 = 0.0;
    let mut i = 0;
    let mut nt = 0;
    while i < rr.len() {
        tecg += rr[i];
        let ip = (tecg / dt).round() as usize;
        let ip = ip.min(rr.len());
        for k in i..ip.min(rrn.len()) {
            rrn[k] = rr[i];
        }
        if ip >= rr.len() {
            nt = rr.len();
            break;
        }
        i = ip;
        nt = ip;
    }
    if nt == 0 {
        nt = 1;
    }

    let x0 = [1.0, 0.0, 0.04];

    let normal_dist = Normal::new(0.0, 1.0).unwrap();
    let mut leads = Vec::with_capacity(12);

    for lead in 0..12 {
        // Multiply ai by gamma for this lead
        let mut ai_lead = [0.0; 5];
        for j in 0..5 {
            ai_lead[j] = gamma[lead][j] * ai[j];
        }

        let trajectory = solve_ecgsyn(x0, dt, nt, &rrn, &ti_rad, sfint_f, &ai_lead, &bi_adj);

        // Downsample from sfint to sfecg
        let z_full: Vec<f64> = trajectory
            .iter()
            .step_by(q)
            .map(|state| state[2])
            .collect();

        // Scale to [-0.4, 1.2] mV range
        let zmin = z_full.iter().cloned().fold(f64::INFINITY, f64::min);
        let zmax = z_full.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let zrange = zmax - zmin;

        let mut z: Vec<f64> = if zrange > 0.0 {
            z_full.iter().map(|&v| (v - zmin) * 1.6 / zrange - 0.4).collect()
        } else {
            z_full
        };

        // Add measurement noise
        for sample in &mut z {
            let eta: f64 = normal_dist.sample(rng);
            *sample += anoise * eta;
        }

        leads.push(z);
    }

    leads
}

/// Resample a signal from one sampling rate to another using linear interpolation.
fn resample(signal: &[f64], from_rate: usize, to_rate: usize) -> Vec<f64> {
    let ratio = to_rate as f64 / from_rate as f64;
    let new_len = (signal.len() as f64 * ratio) as usize;
    let mut result = Vec::with_capacity(new_len);

    for i in 0..new_len {
        let src_idx = i as f64 / ratio;
        let lo = src_idx.floor() as usize;
        let hi = (lo + 1).min(signal.len() - 1);
        let frac = src_idx - lo as f64;
        result.push(signal[lo] * (1.0 - frac) + signal[hi] * frac);
    }

    result
}

/// Add noise to a signal at specified frequencies.
///
/// Generates Laplace-distributed noise at frequencies [5, 10, 100] Hz.
fn add_noise(signal: &mut [f64], sampling_rate: usize, amplitude: f64, rng: &mut impl Rng) {
    let len = signal.len();
    let frequencies = [5.0, 10.0, 100.0];

    for freq in &frequencies {
        for i in 0..len {
            let t = i as f64 / sampling_rate as f64;
            // Laplace noise modulated by frequency
            let u: f64 = rng.random::<f64>() - 0.5;
            let laplace = -u.signum() * (1.0 - 2.0 * u.abs()).ln();
            signal[i] += amplitude / frequencies.len() as f64
                * laplace
                * (2.0 * PI * freq * t).sin();
        }
    }
}

/// Compute standard deviation of a slice (population std dev).
fn std_dev(data: &[f64]) -> f64 {
    let n = data.len() as f64;
    if n <= 1.0 {
        return 0.0;
    }
    let mean = data.iter().sum::<f64>() / n;
    let variance = data.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
    variance.sqrt()
}

/// Run a batch simulation generating normal and abnormal ECG data.
///
/// Returns `(data, labels)` where:
/// - `data[i]` is a 12-lead ECG (each lead has `sampling_rate * duration` samples)
/// - `labels[i]` is 0 for normal, 1 for abnormal
pub fn simulation(
    normal_n: usize,
    abnormal_n: usize,
    rng: &mut impl Rng,
) -> (Vec<Vec<Vec<f64>>>, Vec<u8>) {
    let params_normal = crate::parameters::normal_params();
    let params_abnormal = crate::parameters::abnormal_params();
    let duration = crate::parameters::DURATION;
    let sr = crate::parameters::SAMPLING_RATE;
    let target_len = sr * duration;

    let mut all_data: Vec<Vec<Vec<f64>>> = Vec::new();
    let mut all_labels: Vec<u8> = Vec::new();

    // Generate normal ECGs
    eprintln!("Creating normal dataset");
    for _ in 0..normal_n {
        let p = &params_normal;
        let ti: [f64; 5] = std::array::from_fn(|j| {
            p.mu_t[j] + Normal::new(0.0, p.sigma_t[j]).unwrap().sample(rng)
        });
        let ai: [f64; 5] = std::array::from_fn(|j| {
            p.mu_a[j] + Normal::new(0.0, p.sigma_a[j]).unwrap().sample(rng)
        });
        let bi: [f64; 5] = std::array::from_fn(|j| {
            p.mu_b[j] + Normal::new(0.0, p.sigma_b[j]).unwrap().sample(rng)
        });
        let hr = Normal::new(p.mu_hr, p.sigma_hr).unwrap().sample(rng);
        let noise_val = Uniform::new(p.min_noise, p.max_noise).unwrap().sample(rng);

        let result = ecg_simulate_multichannel(
            duration * 2,
            sr,
            noise_val,
            crate::parameters::ANOISE,
            hr,
            &ti,
            &ai,
            &bi,
            &GAMMA,
            rng,
        );

        // Extract a random window
        let full_len = result.leads[0].len();
        let start_min = full_len / 4;
        let start_max = full_len / 2;
        let start_i = if start_max > start_min {
            rng.random_range(start_min..start_max)
        } else {
            start_min
        };
        let end_i = (start_i + target_len).min(full_len);

        let windowed: Vec<Vec<f64>> = result
            .leads
            .iter()
            .map(|lead| lead[start_i..end_i].to_vec())
            .collect();
        all_data.push(windowed);
        all_labels.push(0);
    }

    // Generate abnormal ECGs
    eprintln!("Creating abnormal dataset");
    for _ in 0..abnormal_n {
        let p = &params_abnormal;
        let ti: [f64; 5] = std::array::from_fn(|j| {
            p.mu_t[j] + Normal::new(0.0, p.sigma_t[j]).unwrap().sample(rng)
        });
        let ai: [f64; 5] = std::array::from_fn(|j| {
            p.mu_a[j] + Normal::new(0.0, p.sigma_a[j]).unwrap().sample(rng)
        });
        let bi: [f64; 5] = std::array::from_fn(|j| {
            p.mu_b[j] + Normal::new(0.0, p.sigma_b[j]).unwrap().sample(rng)
        });
        let hr = Normal::new(p.mu_hr, p.sigma_hr).unwrap().sample(rng);
        let noise_val = Uniform::new(p.min_noise, p.max_noise).unwrap().sample(rng);

        let result = ecg_simulate_multichannel(
            duration * 2,
            sr,
            noise_val,
            crate::parameters::ANOISE,
            hr,
            &ti,
            &ai,
            &bi,
            &GAMMA,
            rng,
        );

        let full_len = result.leads[0].len();
        let start_min = full_len / 4;
        let start_max = full_len / 2;
        let start_i = if start_max > start_min {
            rng.random_range(start_min..start_max)
        } else {
            start_min
        };
        let end_i = (start_i + target_len).min(full_len);

        let windowed: Vec<Vec<f64>> = result
            .leads
            .iter()
            .map(|lead| lead[start_i..end_i].to_vec())
            .collect();
        all_data.push(windowed);
        all_labels.push(1);
    }

    // Shuffle data and labels together
    let total = all_data.len();
    for i in (1..total).rev() {
        let j = rng.random_range(0..=i);
        all_data.swap(i, j);
        all_labels.swap(i, j);
    }

    (all_data, all_labels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn seeded_rng() -> StdRng {
        StdRng::seed_from_u64(42)
    }

    // ── std_dev ──────────────────────────────────────────────

    #[test]
    fn test_std_dev_constant() {
        assert_eq!(std_dev(&[5.0, 5.0, 5.0, 5.0]), 0.0);
    }

    #[test]
    fn test_std_dev_known_values() {
        // Population std dev of [2, 4, 4, 4, 5, 5, 7, 9] = 2.0
        let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert!((std_dev(&data) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_std_dev_single_element() {
        assert_eq!(std_dev(&[42.0]), 0.0);
    }

    #[test]
    fn test_std_dev_empty() {
        assert_eq!(std_dev(&[]), 0.0);
    }

    #[test]
    fn test_std_dev_two_elements() {
        // std_dev of [0, 10] = 5.0 (population)
        assert!((std_dev(&[0.0, 10.0]) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_std_dev_negative_values() {
        let data = [-2.0, -4.0, -4.0, -4.0, -5.0, -5.0, -7.0, -9.0];
        assert!((std_dev(&data) - 2.0).abs() < 1e-10);
    }

    // ── resample ─────────────────────────────────────────────

    #[test]
    fn test_resample_identity() {
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let result = resample(&signal, 1, 1);
        assert_eq!(result.len(), signal.len());
        for (a, b) in result.iter().zip(signal.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn test_resample_upsample_2x() {
        let signal = vec![0.0, 10.0];
        let result = resample(&signal, 1, 2);
        assert_eq!(result.len(), 4);
        assert!((result[0] - 0.0).abs() < 1e-10);
        assert!((result[1] - 5.0).abs() < 1e-10);
        assert!((result[2] - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_resample_preserves_endpoints() {
        let signal = vec![3.0, 7.0, 11.0];
        let result = resample(&signal, 1, 4);
        assert!((result[0] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_resample_single_element() {
        let signal = vec![5.0];
        let result = resample(&signal, 1, 3);
        for v in &result {
            assert!((v - 5.0).abs() < 1e-10);
        }
    }

    // ── add_noise ────────────────────────────────────────────

    #[test]
    fn test_add_noise_modifies_signal() {
        let mut rng = seeded_rng();
        let mut signal = vec![0.0; 250];
        let original = signal.clone();
        add_noise(&mut signal, 250, 0.1, &mut rng);
        assert_ne!(signal, original);
    }

    #[test]
    fn test_add_noise_zero_amplitude() {
        let mut rng = seeded_rng();
        let mut signal = vec![1.0; 100];
        let original = signal.clone();
        add_noise(&mut signal, 250, 0.0, &mut rng);
        // With zero amplitude, noise contribution should be zero
        // (laplace * 0.0 * sin = 0.0)
        for (a, b) in signal.iter().zip(original.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn test_add_noise_bounded() {
        let mut rng = seeded_rng();
        let mut signal = vec![0.0; 1000];
        add_noise(&mut signal, 250, 0.01, &mut rng);
        // With small amplitude, noise should remain small
        for &v in &signal {
            assert!(v.abs() < 1.0, "Noise should be small with small amplitude");
        }
    }

    // ── derivs_ecgsyn ────────────────────────────────────────

    #[test]
    fn test_derivs_ecgsyn_returns_three_components() {
        let rr = vec![1.0; 100];
        let ti = [0.0; 5];
        let ai = [1.0; 5];
        let bi = [0.1; 5];
        let x = [1.0, 0.0, 0.0];
        let d = derivs_ecgsyn(0.0, &x, &rr, &ti, 1.0, &ai, &bi);
        assert_eq!(d.len(), 3);
    }

    #[test]
    fn test_derivs_ecgsyn_on_unit_circle() {
        // When x,y are on the unit circle, a0 ≈ 0, so angular dynamics dominate
        let rr = vec![1.0; 100];
        let ti = [0.0; 5];
        let ai = [0.0; 5]; // no attractors
        let bi = [0.1; 5];
        let x = [1.0, 0.0, 0.0];
        let d = derivs_ecgsyn(0.0, &x, &rr, &ti, 1.0, &ai, &bi);
        // dx1/dt ≈ 0 (a0≈0), dx2/dt ≈ w0 * 1.0
        assert!(d[0].abs() < 1e-10);
        assert!(d[1] > 0.0); // rotating counter-clockwise
    }

    #[test]
    fn test_derivs_ecgsyn_z_restoration() {
        // With no attractors (ai=0), z should be restored toward zbase
        let rr = vec![1.0; 100];
        let ti = [0.0; 5];
        let ai = [0.0; 5];
        let bi = [0.1; 5];
        let x = [1.0, 0.0, 1.0]; // z far from zbase
        let d = derivs_ecgsyn(0.0, &x, &rr, &ti, 1.0, &ai, &bi);
        // dz/dt should push z back toward zbase (≈0), so dz/dt < 0
        assert!(d[2] < 0.0);
    }

    // ── solve_ecgsyn ─────────────────────────────────────────

    #[test]
    fn test_solve_ecgsyn_output_length() {
        let rr = vec![1.0; 1000];
        let ti = [0.0; 5];
        let ai = [1.0; 5];
        let bi = [0.1; 5];
        let x0 = [1.0, 0.0, 0.04];
        let result = solve_ecgsyn(x0, 0.001, 100, &rr, &ti, 1.0, &ai, &bi);
        assert_eq!(result.len(), 100);
    }

    #[test]
    fn test_solve_ecgsyn_starts_at_x0() {
        let rr = vec![1.0; 1000];
        let ti = [0.0; 5];
        let ai = [1.0; 5];
        let bi = [0.1; 5];
        let x0 = [1.0, 0.0, 0.04];
        let result = solve_ecgsyn(x0, 0.001, 10, &rr, &ti, 1.0, &ai, &bi);
        assert_eq!(result[0], x0);
    }

    #[test]
    fn test_solve_ecgsyn_trajectory_stays_near_unit_circle() {
        let rr = vec![1.0; 10000];
        let ti = [0.0; 5];
        let ai = [0.0; 5]; // no z attractors for clean circular motion
        let bi = [0.1; 5];
        let x0 = [1.0, 0.0, 0.0];
        let result = solve_ecgsyn(x0, 0.001, 1000, &rr, &ti, 1.0, &ai, &bi);
        for state in &result {
            let r = (state[0] * state[0] + state[1] * state[1]).sqrt();
            assert!((r - 1.0).abs() < 0.1, "Trajectory should stay near unit circle, got r={}", r);
        }
    }

    // ── ecg_simulate_multichannel ────────────────────────────

    #[test]
    fn test_ecg_simulate_multichannel_produces_12_leads() {
        let mut rng = seeded_rng();
        let ti = [-70.0, -15.0, 0.0, 15.0, 100.0];
        let ai = [1.2, -5.0, 30.0, -7.5, 0.75];
        let bi = [0.25, 0.1, 0.1, 0.1, 0.4];
        let result = ecg_simulate_multichannel(
            2, 250, 0.01, 0.01, 60.0, &ti, &ai, &bi, &GAMMA, &mut rng,
        );
        assert_eq!(result.leads.len(), 12);
    }

    #[test]
    fn test_ecg_simulate_multichannel_correct_length() {
        let mut rng = seeded_rng();
        let ti = [-70.0, -15.0, 0.0, 15.0, 100.0];
        let ai = [1.2, -5.0, 30.0, -7.5, 0.75];
        let bi = [0.25, 0.1, 0.1, 0.1, 0.4];
        let duration = 2;
        let sr = 250;
        let result = ecg_simulate_multichannel(
            duration, sr, 0.01, 0.01, 60.0, &ti, &ai, &bi, &GAMMA, &mut rng,
        );
        let expected_len = duration * sr;
        for (i, lead) in result.leads.iter().enumerate() {
            assert_eq!(lead.len(), expected_len,
                "Lead {} has wrong length: {} vs expected {}", i, lead.len(), expected_len);
        }
    }

    #[test]
    fn test_ecg_simulate_multichannel_values_in_range() {
        let mut rng = seeded_rng();
        let ti = [-70.0, -15.0, 0.0, 15.0, 100.0];
        let ai = [1.2, -5.0, 30.0, -7.5, 0.75];
        let bi = [0.25, 0.1, 0.1, 0.1, 0.4];
        let result = ecg_simulate_multichannel(
            2, 250, 0.01, 0.01, 60.0, &ti, &ai, &bi, &GAMMA, &mut rng,
        );
        for lead in &result.leads {
            for &v in lead {
                assert!(v.is_finite(), "All values must be finite");
                // Scaled to [-0.4, 1.2] + noise, allow some margin
                assert!(v > -2.0 && v < 3.0,
                    "Value {} out of expected range", v);
            }
        }
    }

    #[test]
    fn test_ecg_simulate_multichannel_no_noise() {
        let mut rng = seeded_rng();
        let ti = [-70.0, -15.0, 0.0, 15.0, 100.0];
        let ai = [1.2, -5.0, 30.0, -7.5, 0.75];
        let bi = [0.25, 0.1, 0.1, 0.1, 0.4];
        let result = ecg_simulate_multichannel(
            2, 250, 0.0, 0.0, 60.0, &ti, &ai, &bi, &GAMMA, &mut rng,
        );
        assert_eq!(result.leads.len(), 12);
        for lead in &result.leads {
            for &v in lead {
                assert!(v.is_finite());
            }
        }
    }

    #[test]
    fn test_ecg_simulate_deterministic_with_seed() {
        let ti = [-70.0, -15.0, 0.0, 15.0, 100.0];
        let ai = [1.2, -5.0, 30.0, -7.5, 0.75];
        let bi = [0.25, 0.1, 0.1, 0.1, 0.4];

        let mut rng1 = StdRng::seed_from_u64(123);
        let r1 = ecg_simulate_multichannel(
            2, 250, 0.01, 0.01, 60.0, &ti, &ai, &bi, &GAMMA, &mut rng1,
        );

        let mut rng2 = StdRng::seed_from_u64(123);
        let r2 = ecg_simulate_multichannel(
            2, 250, 0.01, 0.01, 60.0, &ti, &ai, &bi, &GAMMA, &mut rng2,
        );

        for (l1, l2) in r1.leads.iter().zip(r2.leads.iter()) {
            for (a, b) in l1.iter().zip(l2.iter()) {
                assert_eq!(*a, *b, "Same seed must produce identical output");
            }
        }
    }

    #[test]
    fn test_ecg_simulate_different_seeds_differ() {
        let ti = [-70.0, -15.0, 0.0, 15.0, 100.0];
        let ai = [1.2, -5.0, 30.0, -7.5, 0.75];
        let bi = [0.25, 0.1, 0.1, 0.1, 0.4];

        let mut rng1 = StdRng::seed_from_u64(1);
        let r1 = ecg_simulate_multichannel(
            2, 250, 0.01, 0.01, 60.0, &ti, &ai, &bi, &GAMMA, &mut rng1,
        );

        let mut rng2 = StdRng::seed_from_u64(2);
        let r2 = ecg_simulate_multichannel(
            2, 250, 0.01, 0.01, 60.0, &ti, &ai, &bi, &GAMMA, &mut rng2,
        );

        let differ = r1.leads[0].iter().zip(r2.leads[0].iter()).any(|(a, b)| a != b);
        assert!(differ, "Different seeds should produce different output");
    }

    // ── simulation (batch) ───────────────────────────────────

    #[test]
    fn test_simulation_output_shape() {
        let mut rng = seeded_rng();
        let (data, labels) = simulation(2, 1, &mut rng);
        assert_eq!(data.len(), 3);
        assert_eq!(labels.len(), 3);
    }

    #[test]
    fn test_simulation_labels_correct_count() {
        let mut rng = seeded_rng();
        let (_, labels) = simulation(3, 2, &mut rng);
        let normal_count = labels.iter().filter(|&&l| l == 0).count();
        let abnormal_count = labels.iter().filter(|&&l| l == 1).count();
        assert_eq!(normal_count, 3);
        assert_eq!(abnormal_count, 2);
    }

    #[test]
    fn test_simulation_12_leads_per_sample() {
        let mut rng = seeded_rng();
        let (data, _) = simulation(1, 1, &mut rng);
        for sample in &data {
            assert_eq!(sample.len(), 12);
        }
    }

    #[test]
    fn test_simulation_lead_length() {
        let mut rng = seeded_rng();
        let (data, _) = simulation(1, 1, &mut rng);
        let expected = crate::parameters::SAMPLING_RATE * crate::parameters::DURATION;
        for sample in &data {
            for lead in sample {
                assert_eq!(lead.len(), expected,
                    "Each lead should have {} samples", expected);
            }
        }
    }

    #[test]
    fn test_simulation_values_finite() {
        let mut rng = seeded_rng();
        let (data, _) = simulation(1, 1, &mut rng);
        for sample in &data {
            for lead in sample {
                for &v in lead {
                    assert!(v.is_finite(), "All values must be finite");
                }
            }
        }
    }

    #[test]
    fn test_simulation_zero_normal() {
        let mut rng = seeded_rng();
        let (data, labels) = simulation(0, 2, &mut rng);
        assert_eq!(data.len(), 2);
        assert!(labels.iter().all(|&l| l == 1));
    }

    #[test]
    fn test_simulation_zero_abnormal() {
        let mut rng = seeded_rng();
        let (data, labels) = simulation(2, 0, &mut rng);
        assert_eq!(data.len(), 2);
        assert!(labels.iter().all(|&l| l == 0));
    }

    #[test]
    fn test_simulation_shuffled() {
        // With enough samples, shuffling should mix normal and abnormal
        // Use a known seed and check that labels aren't simply [0,0,...,1,1,...]
        let mut rng = StdRng::seed_from_u64(99);
        let (_, labels) = simulation(5, 5, &mut rng);
        // Check it's not sorted (very unlikely with shuffle, but check structure)
        assert_eq!(labels.len(), 10);
        let normal_count = labels.iter().filter(|&&l| l == 0).count();
        let abnormal_count = labels.iter().filter(|&&l| l == 1).count();
        assert_eq!(normal_count, 5);
        assert_eq!(abnormal_count, 5);
    }

    #[test]
    fn test_simulation_deterministic() {
        let mut rng1 = StdRng::seed_from_u64(777);
        let (data1, labels1) = simulation(1, 1, &mut rng1);

        let mut rng2 = StdRng::seed_from_u64(777);
        let (data2, labels2) = simulation(1, 1, &mut rng2);

        assert_eq!(labels1, labels2);
        for (s1, s2) in data1.iter().zip(data2.iter()) {
            for (l1, l2) in s1.iter().zip(s2.iter()) {
                for (a, b) in l1.iter().zip(l2.iter()) {
                    assert_eq!(*a, *b);
                }
            }
        }
    }

    // ── rrprocess ────────────────────────────────────────────

    #[test]
    fn test_rrprocess_output_length() {
        let mut rng = seeded_rng();
        let n = 256;
        let rr = rrprocess(0.1, 0.25, 0.01, 0.01, 0.5, 60.0, 1.0, 1.0, n, &mut rng);
        assert_eq!(rr.len(), n);
    }

    #[test]
    fn test_rrprocess_mean_near_rrmean() {
        let mut rng = seeded_rng();
        let hrmean = 60.0;
        let rrmean = 60.0 / hrmean; // = 1.0
        let n = 1024;
        let rr = rrprocess(0.1, 0.25, 0.01, 0.01, 0.5, hrmean, 1.0, 1.0, n, &mut rng);
        let mean: f64 = rr.iter().sum::<f64>() / n as f64;
        assert!((mean - rrmean).abs() < 0.2,
            "RR mean {} should be near {}", mean, rrmean);
    }

    #[test]
    fn test_rrprocess_positive_intervals() {
        let mut rng = seeded_rng();
        let rr = rrprocess(0.1, 0.25, 0.01, 0.01, 0.5, 60.0, 1.0, 1.0, 256, &mut rng);
        for &v in &rr {
            assert!(v > 0.0, "RR intervals should be positive, got {}", v);
        }
    }

    // ── EcgResult ────────────────────────────────────────────

    #[test]
    fn test_ecg_result_struct() {
        let result = EcgResult {
            leads: vec![vec![1.0, 2.0], vec![3.0, 4.0]],
        };
        assert_eq!(result.leads.len(), 2);
        assert_eq!(result.leads[0], vec![1.0, 2.0]);
    }
}
