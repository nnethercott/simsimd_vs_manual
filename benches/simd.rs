use divan::{self, counter::BytesCount};
use rand::Rng;
use simsimd::SpatialSimilarity;
use simsimd_vs_manual::dot;

fn main() {
    divan::main();
}

fn gen_data() -> Vec<f32> {
    let mut two_vecs = [f32::default(); 1536];
    rand::rng().fill(&mut two_vecs);
    two_vecs.to_vec()
}

#[divan::bench(sample_count = 1000, sample_size = 100, min_time = 5)]
fn simd_with_avx(bencher: divan::Bencher) {
    bencher
        .with_inputs(gen_data)
        .input_counter(|v| BytesCount::of_slice(v))
        .bench_values(|two_vecs| dot(&two_vecs[..768], &two_vecs[768..]));
}

#[divan::bench(sample_count = 1000, sample_size = 100, min_time = 5)]
fn simd_with_simsimd(bencher: divan::Bencher) {
    bencher
        .with_inputs(gen_data)
        .input_counter(|v| BytesCount::of_slice(v))
        .bench_values(|two_vecs| {
            <f32 as SpatialSimilarity>::dot(&two_vecs[..768], &two_vecs[768..])
        });
}
