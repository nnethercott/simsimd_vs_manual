use crate::avx::dot_similarity_avx;

pub mod avx;

#[cfg(feature="nate")]
pub fn is_512_avail() -> bool{
   is_x86_feature_detected!("avx512f") 
}

pub fn dot(v: &[f32], w: &[f32]) -> f32 {
    if is_x86_feature_detected!("fma") && is_x86_feature_detected!("avx") {
        return unsafe { dot_similarity_avx(v, w) };
    } else {
        panic!("get a better computer")
    }
}

// NOTE: flaky cause of floating point arithmetic but hey
#[cfg(test)]
mod tests {
    use rand::Rng;
    use simsimd::SpatialSimilarity;

    #[test]
    fn sanity() {
        let mut v1 = [0.0f32; 511];
        let mut v2 = [0.0f32; 511];

        rand::rng().fill(&mut v1);
        rand::rng().fill(&mut v2);

        assert_eq!(crate::dot(&v1, &v2), f32::dot(&v1, &v2).unwrap() as f32);
    }
}
