/// Sampling rate in Hz.
pub const SAMPLING_RATE: usize = 250;

/// Duration in seconds.
pub const DURATION: usize = 10;

/// Lead names for 12-lead ECG.
pub const LEADS: [&str; 12] = [
    "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6",
];

/// Gamma matrix (12x5) to modify the five waves' amplitudes of 12 leads (P, Q, R, S, T).
pub const GAMMA: [[f64; 5]; 12] = [
    [1.0, 0.1, 1.0, 1.2, 1.0],
    [2.0, 0.2, 0.2, 0.2, 3.0],
    [1.0, -0.1, -0.8, -1.1, 2.5],
    [-1.0, -0.05, -0.8, -0.5, -1.2],
    [0.05, 0.05, 1.0, 1.0, 1.0],
    [1.0, -0.05, -0.1, -0.1, 3.0],
    [-0.5, 0.05, 0.2, 0.5, 1.0],
    [0.05, 0.05, 1.3, 2.5, 2.0],
    [1.0, 0.05, 1.0, 2.0, 1.0],
    [1.2, 0.05, 1.0, 2.0, 2.0],
    [1.5, 0.1, 0.8, 1.0, 2.0],
    [1.8, 0.05, 0.5, 0.1, 2.0],
];

/// Additive noise amplitude.
pub const ANOISE: f64 = 0.01;

/// Parameters for ECG waveform generation.
///
/// Fields correspond to PQRST wave parameters:
/// - `mu_hr`, `sigma_hr`: heart rate mean and standard deviation
/// - `min_noise`, `max_noise`: noise amplitude range
/// - `mu_t`: starting position along the circle of each interval (degrees)
/// - `mu_a`: amplitude of each spike
/// - `mu_b`: width of each spike
/// - `sigma_t`, `sigma_a`, `sigma_b`: standard deviations for randomization
#[derive(Debug, Clone)]
pub struct EcgParams {
    pub mu_hr: f64,
    pub sigma_hr: f64,
    pub min_noise: f64,
    pub max_noise: f64,
    pub mu_t: [f64; 5],
    pub sigma_t: [f64; 5],
    pub mu_a: [f64; 5],
    pub sigma_a: [f64; 5],
    pub mu_b: [f64; 5],
    pub sigma_b: [f64; 5],
}

/// Normal ECG parameters.
pub fn normal_params() -> EcgParams {
    let mu_a = [1.2, -5.0, 30.0, -7.5, 0.75];
    let mu_b = [0.25, 0.1, 0.1, 0.1, 0.4];
    EcgParams {
        mu_hr: 60.0,
        sigma_hr: 7.0,
        min_noise: 0.01,
        max_noise: 0.1,
        mu_t: [-70.0, -15.0, 0.0, 15.0, 100.0],
        sigma_t: [3.0; 5],
        mu_a,
        sigma_a: mu_a.map(|v| v.abs() / 5.0),
        mu_b,
        sigma_b: mu_b.map(|v| v.abs() / 5.0),
    }
}

/// Abnormal ECG parameters.
pub fn abnormal_params() -> EcgParams {
    // Note: sigma_a and sigma_b use normal mu_a/mu_b values (matching Python code).
    let mu_a_normal = [1.2, -5.0, 30.0, -7.5, 0.75];
    let mu_b_normal = [0.25, 0.1, 0.1, 0.1, 0.4];
    EcgParams {
        mu_hr: 60.0,
        sigma_hr: 7.0,
        min_noise: 0.01,
        max_noise: 0.1,
        mu_t: [-70.0, -15.0, 0.0, 15.0, 100.0],
        sigma_t: [3.0; 5],
        mu_a: [1.2, -4.0, 25.0, -6.5, 0.75],
        sigma_a: mu_a_normal.map(|v: f64| v.abs() / 5.0),
        mu_b: [0.25, 0.1, 0.1, 0.1, 0.4],
        sigma_b: mu_b_normal.map(|v: f64| v.abs() / 5.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constants() {
        assert_eq!(SAMPLING_RATE, 250);
        assert_eq!(DURATION, 10);
        assert_eq!(LEADS.len(), 12);
        assert_eq!(GAMMA.len(), 12);
        for row in &GAMMA {
            assert_eq!(row.len(), 5);
        }
        assert!(ANOISE > 0.0);
    }

    #[test]
    fn test_lead_names() {
        let expected = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];
        assert_eq!(LEADS, expected);
    }

    #[test]
    fn test_normal_params_heart_rate() {
        let p = normal_params();
        assert_eq!(p.mu_hr, 60.0);
        assert_eq!(p.sigma_hr, 7.0);
    }

    #[test]
    fn test_normal_params_noise_range() {
        let p = normal_params();
        assert!(p.min_noise < p.max_noise);
        assert!(p.min_noise > 0.0);
    }

    #[test]
    fn test_normal_params_five_waves() {
        let p = normal_params();
        assert_eq!(p.mu_t.len(), 5);
        assert_eq!(p.mu_a.len(), 5);
        assert_eq!(p.mu_b.len(), 5);
        assert_eq!(p.sigma_t.len(), 5);
        assert_eq!(p.sigma_a.len(), 5);
        assert_eq!(p.sigma_b.len(), 5);
    }

    #[test]
    fn test_normal_params_sigma_derived_from_mu() {
        let p = normal_params();
        for i in 0..5 {
            let expected_sigma_a = p.mu_a[i].abs() / 5.0;
            assert!((p.sigma_a[i] - expected_sigma_a).abs() < 1e-10);
            let expected_sigma_b = p.mu_b[i].abs() / 5.0;
            assert!((p.sigma_b[i] - expected_sigma_b).abs() < 1e-10);
        }
    }

    #[test]
    fn test_normal_params_sigma_t_uniform() {
        let p = normal_params();
        for &s in &p.sigma_t {
            assert_eq!(s, 3.0);
        }
    }

    #[test]
    fn test_normal_params_bi_positive() {
        let p = normal_params();
        for &b in &p.mu_b {
            assert!(b > 0.0, "Gaussian widths must be positive");
        }
    }

    #[test]
    fn test_abnormal_params_heart_rate() {
        let p = abnormal_params();
        assert_eq!(p.mu_hr, 60.0);
        assert_eq!(p.sigma_hr, 7.0);
    }

    #[test]
    fn test_abnormal_params_differs_from_normal() {
        let n = normal_params();
        let a = abnormal_params();
        // Abnormal has different Q, R, S amplitudes
        assert_ne!(n.mu_a[1], a.mu_a[1]); // Q wave
        assert_ne!(n.mu_a[2], a.mu_a[2]); // R wave
        assert_ne!(n.mu_a[3], a.mu_a[3]); // S wave
    }

    #[test]
    fn test_abnormal_params_sigma_uses_normal_mu() {
        let n = normal_params();
        let a = abnormal_params();
        // sigma_a and sigma_b should be derived from normal mu values
        for i in 0..5 {
            assert!((a.sigma_a[i] - n.mu_a[i].abs() / 5.0).abs() < 1e-10);
            assert!((a.sigma_b[i] - n.mu_b[i].abs() / 5.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_abnormal_params_same_timing_as_normal() {
        let n = normal_params();
        let a = abnormal_params();
        assert_eq!(n.mu_t, a.mu_t);
        assert_eq!(n.sigma_t, a.sigma_t);
    }

    #[test]
    fn test_ecg_params_clone() {
        let p = normal_params();
        let p2 = p.clone();
        assert_eq!(p.mu_hr, p2.mu_hr);
        assert_eq!(p.mu_a, p2.mu_a);
    }

    #[test]
    fn test_ecg_params_debug() {
        let p = normal_params();
        let debug_str = format!("{:?}", p);
        assert!(debug_str.contains("mu_hr"));
    }

    #[test]
    fn test_gamma_lead_i_has_positive_r_wave() {
        // Lead I (index 0) should have a positive R wave amplitude modifier
        assert!(GAMMA[0][2] > 0.0);
    }

    #[test]
    fn test_gamma_avr_inverted() {
        // aVR (index 3) typically has inverted P, R, T waves
        assert!(GAMMA[3][0] < 0.0); // P wave inverted
        assert!(GAMMA[3][2] < 0.0); // R wave inverted
        assert!(GAMMA[3][4] < 0.0); // T wave inverted
    }

    #[test]
    fn test_pqrst_ordering() {
        let p = normal_params();
        // mu_t should be in ascending order: P < Q < R < S < T
        for i in 0..4 {
            assert!(p.mu_t[i] < p.mu_t[i + 1],
                "PQRST timing must be in ascending order");
        }
    }
}
