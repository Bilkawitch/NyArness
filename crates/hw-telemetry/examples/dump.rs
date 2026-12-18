//! Print a few raw telemetry snapshots:
//! `cargo run -p hw-telemetry --example dump`

use hw_telemetry::TelemetrySampler;
use std::time::Duration;

fn main() {
    let mut sampler = TelemetrySampler::new().expect("telemetry init");
    println!("worker pid: {:?}", sampler.worker_pid());
    for step in 0..3 {
        let snapshot = sampler.sample();
        println!("--- sample {step} ---");
        println!("{snapshot:#?}");
        std::thread::sleep(Duration::from_millis(500));
    }
}
