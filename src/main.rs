mod ecg_simulate;
mod parameters;

use rand::SeedableRng;
use rand::rngs::StdRng;

fn main() {
    let normal_n = 3;
    let abnormal_n = 3;

    let mut rng = StdRng::from_os_rng();

    let (data, labels) = ecg_simulate::simulation(normal_n, abnormal_n, &mut rng);

    eprintln!(
        "data shape: ({}, {}, {})",
        data.len(),
        data[0].len(),
        data[0][0].len()
    );
    eprintln!("labels: {:?}", labels);

    // Print first lead of first sample as CSV for verification
    println!("sample,lead,time,value");
    for (sample_idx, sample) in data.iter().enumerate() {
        for (lead_idx, lead) in sample.iter().enumerate() {
            for (t, &val) in lead.iter().enumerate() {
                println!("{},{},{},{:.6}", sample_idx, lead_idx, t, val);
            }
        }
    }
}
