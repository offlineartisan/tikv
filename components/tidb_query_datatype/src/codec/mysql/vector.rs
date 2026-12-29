// Copyright 2024 TiKV Project Authors. Licensed under Apache-2.0.

use std::cmp::Ordering;

use codec::prelude::*;

use crate::codec::Result;

const F32_SIZE: usize = std::mem::size_of::<f32>();

// TODO: Implement generic version
#[derive(Clone, Eq, Hash, PartialEq)]
pub struct VectorFloat32 {
    // Use Vec<u8> instead of Vec<f32> to avoid reading from unaligned bytes. For example,
    // bytes read from protobuf is usually not aligned by f32.
    pub value: Vec<u8>,
}

impl Ord for VectorFloat32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_ref().cmp(&other.as_ref())
    }
}

impl PartialOrd for VectorFloat32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl VectorFloat32 {
    pub fn new(value: Vec<u8>) -> Result<Self> {
        _ = VectorFloat32Ref::new(&value[..])?;
        Ok(VectorFloat32 { value })
    }

    pub fn from_f32(value: Vec<f32>) -> Result<Self> {
        let value_u8: &[u8] = bytemuck::cast_slice(&value);
        VectorFloat32::new(value_u8.to_owned())
    }

    pub fn as_ref(&self) -> VectorFloat32Ref<'_> {
        VectorFloat32Ref { value: &self.value }
    }
}

impl std::fmt::Display for VectorFloat32 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_ref())
    }
}

impl std::fmt::Debug for VectorFloat32 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_ref())
    }
}

pub trait VectorFloat32DatumPayloadChunkEncoder: BufferWriter {
    fn write_vector_float32_to_chunk_by_datum_payload(&mut self, src_payload: &[u8]) -> Result<()> {
        // VectorFloat32's chunk format is same as binary format.
        self.write_bytes(src_payload)?;
        Ok(())
    }
}

impl<T: BufferWriter> VectorFloat32DatumPayloadChunkEncoder for T {}

impl<T: BufferWriter> VectorFloat32Encoder for T {}

pub trait VectorFloat32Decoder: NumberDecoder {
    // `read_vector_float32_ref` decodes value encoded by `write_vector_float32`
    // before.
    fn read_vector_float32_ref(&mut self) -> Result<VectorFloat32Ref<'_>> {
        if !cfg!(target_endian = "little") {
            return Err(box_err!("VectorFloat32 only support Little Endian"));
        }

        if self.bytes().is_empty() {
            return VectorFloat32Ref::new(&[]);
        }
        let n = self.read_u32_le()? as usize;
        let data_size = n * F32_SIZE;
        let data = self.read_bytes(data_size)?;
        VectorFloat32Ref::new(data)
    }

    // `read_vector_float32` decodes value encoded by `write_vector_float32` before.
    fn read_vector_float32(&mut self) -> Result<VectorFloat32> {
        let r = self.read_vector_float32_ref()?;
        Ok(r.to_owned())
    }
}

impl<T: BufferReader> VectorFloat32Decoder for T {}

/// Represents a reference of VectorFloat32 value aiming to reduce memory copy.
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub struct VectorFloat32Ref<'a> {
    // Use &[u8] instead of &[u32] to allow reading from unaligned bytes. For example,
    // bytes read from protobuf is usually not aligned by f32.
    value: &'a [u8],
}

impl Ord for VectorFloat32Ref<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        let la = self.len();
        let lb = other.len();
        let common_len = std::cmp::min(la, lb);
        for i in 0..common_len {
            if self.index(i) > other.index(i) {
                return Ordering::Greater;
            } else if self.index(i) < other.index(i) {
                return Ordering::Less;
            }
        }
        la.cmp(&lb)
    }
}

impl PartialOrd for VectorFloat32Ref<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<'a> VectorFloat32Ref<'a> {
    pub fn new(value: &[u8]) -> Result<VectorFloat32Ref<'_>> {
        if !value.len().is_multiple_of(F32_SIZE) {
            return Err(box_err!("Vector length error. Please check the input."));
        }
        let check_vec = VectorFloat32Ref { value };
        for i in 0..check_vec.len() {
            if check_vec.index(i).is_nan() {
                return Err(box_err!("NaN not allowed in vector"));
            }
            if check_vec.index(i).is_infinite() {
                return Err(box_err!("infinite value not allowed in vector"));
            }
        }
        Ok(check_vec)
    }

    pub fn from_f32(value: &[f32]) -> Result<VectorFloat32Ref<'_>> {
        let vec_u8: &[u8] = bytemuck::cast_slice(value);
        VectorFloat32Ref::new(vec_u8)
    }

    pub fn encoded_len(&self) -> usize {
        self.value.len() + std::mem::size_of::<u32>()
    }

    pub fn to_owned(&self) -> VectorFloat32 {
        VectorFloat32 {
            value: self.value.to_owned(),
        }
    }

    pub fn len(&self) -> usize {
        self.value.len() / F32_SIZE
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cold]
    #[inline(never)]
    fn dim_mismatch_err(a_len: usize, b_len: usize) -> crate::codec::Error {
        box_err!("vectors have different dimensions: {} and {}", a_len, b_len)
    }

    #[inline]
    fn check_dims(&self, b: VectorFloat32Ref<'a>) -> Result<()> {
        if self.len() != b.len() {
            return Err(Self::dim_mismatch_err(self.len(), b.len()));
        }
        Ok(())
    }

    fn index(&self, idx: usize) -> f32 {
        if idx > self.len() {
            panic!(
                "Index out of bounds: index = {}, length = {}",
                idx,
                self.len()
            );
        }
        let byte_index: usize = idx * F32_SIZE;
        unsafe {
            let float_ptr = self.value.as_ptr().add(byte_index) as *const f32;
            float_ptr.read_unaligned()
        }
    }

    // An unsafe function to get the 'f32' value without boundary check.
    // it will check the bounding in debug model and remove the check in
    // release.
    unsafe fn index_unchecked(&self, idx: usize) -> f32 {
        #[cfg(debug_assertions)]
        {
            if idx > self.len() {
                panic!(
                    "Index out of bounds: index = {}, length = {}",
                    idx,
                    self.len()
                );
            }
        }
        let byte_index: usize = idx * 4;
        let float_ptr = self.value.as_ptr().add(byte_index) as *const f32;
        float_ptr.read_unaligned()
    }

    #[inline]
    fn l2_squared_distance_scalar(&self, b: VectorFloat32Ref<'a>) -> f64 {
        let mut distance: f32 = 0.0;
        for i in 0..self.len() {
            let diff = unsafe { self.index_unchecked(i) - b.index_unchecked(i) };
            distance += diff * diff;
        }
        distance as f64
    }

    #[inline]
    pub fn l2_squared_distance(&self, b: VectorFloat32Ref<'a>) -> Result<f64> {
        self.check_dims(b)?;
        #[cfg(target_arch = "x86_64")]
        if self.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return Ok(unsafe {
                x86_64_simd::l2_squared_distance_avx2_fma(
                    self.value.as_ptr() as *const f32,
                    b.value.as_ptr() as *const f32,
                    self.len(),
                )
            });
        }
        Ok(self.l2_squared_distance_scalar(b))
    }

    #[inline]
    pub fn l2_distance(&self, b: VectorFloat32Ref<'a>) -> Result<f64> {
        Ok(self.l2_squared_distance(b)?.sqrt())
    }

    #[inline]
    fn inner_product_scalar(&self, b: VectorFloat32Ref<'a>) -> f64 {
        let mut distance: f32 = 0.0;
        for i in 0..self.len() {
            distance += unsafe { self.index_unchecked(i) * b.index_unchecked(i) };
        }
        distance as f64
    }

    #[inline]
    pub fn inner_product(&self, b: VectorFloat32Ref<'a>) -> Result<f64> {
        self.check_dims(b)?;
        #[cfg(target_arch = "x86_64")]
        if self.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return Ok(unsafe {
                x86_64_simd::inner_product_avx2_fma(
                    self.value.as_ptr() as *const f32,
                    b.value.as_ptr() as *const f32,
                    self.len(),
                )
            });
        }
        Ok(self.inner_product_scalar(b))
    }

    #[inline]
    fn cosine_distance_scalar(&self, b: VectorFloat32Ref<'a>) -> f64 {
        let mut distance: f32 = 0.0;
        let mut norma: f32 = 0.0;
        let mut normb: f32 = 0.0;
        for i in 0..self.len() {
            unsafe {
                let va = self.index_unchecked(i);
                let vb = b.index_unchecked(i);
                distance += va * vb;
                norma += va * va;
                normb += vb * vb;
            }
        }
        cosine_finalize(distance, norma, normb)
    }

    #[inline]
    pub fn cosine_distance(&self, b: VectorFloat32Ref<'a>) -> Result<f64> {
        self.check_dims(b)?;
        #[cfg(target_arch = "x86_64")]
        if self.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return Ok(unsafe {
                x86_64_simd::cosine_distance_avx2_fma(
                    self.value.as_ptr() as *const f32,
                    b.value.as_ptr() as *const f32,
                    self.len(),
                )
            });
        }
        Ok(self.cosine_distance_scalar(b))
    }

    #[inline]
    fn l1_distance_scalar(&self, b: VectorFloat32Ref<'a>) -> f64 {
        let mut distance: f32 = 0.0;
        for i in 0..self.len() {
            let diff = unsafe { self.index_unchecked(i) - b.index_unchecked(i) };
            distance += diff.abs();
        }
        distance as f64
    }

    #[inline]
    pub fn l1_distance(&self, b: VectorFloat32Ref<'a>) -> Result<f64> {
        self.check_dims(b)?;
        #[cfg(target_arch = "x86_64")]
        if self.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            return Ok(unsafe {
                x86_64_simd::l1_distance_avx2(
                    self.value.as_ptr() as *const f32,
                    b.value.as_ptr() as *const f32,
                    self.len(),
                )
            });
        }
        Ok(self.l1_distance_scalar(b))
    }

    #[inline]
    fn l2_norm_scalar(&self) -> f64 {
        // Note: We align the impl with pgvector: Only l2_norm use double
        // precision during calculation.
        let mut norm: f64 = 0.0;
        for i in 0..self.len() {
            let v = unsafe { self.index_unchecked(i) as f64 };
            norm += v * v;
        }
        norm.sqrt()
    }

    #[inline]
    pub fn l2_norm(&self) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if self.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe {
                x86_64_simd::l2_norm_avx2_fma(self.value.as_ptr() as *const f32, self.len())
            };
        }
        self.l2_norm_scalar()
    }
}

#[inline(always)]
fn cosine_finalize(distance: f32, norma: f32, normb: f32) -> f64 {
    let similarity = (distance as f64) / ((norma as f64) * (normb as f64)).sqrt();
    if similarity.is_nan() {
        // Divide by zero
        return f64::NAN;
    }
    let similarity = similarity.clamp(-1.0, 1.0);
    1.0 - similarity
}

#[cfg(target_arch = "x86_64")]
mod x86_64_simd {
    use std::arch::x86_64::*;

    use super::cosine_finalize;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let hi2 = _mm_movehl_ps(shuf, s2);
        _mm_cvtss_f32(_mm_add_ss(s2, hi2))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_pd(v: __m256d) -> f64 {
        let lo = _mm256_castpd256_pd128(v);
        let hi = _mm256_extractf128_pd::<1>(v);
        let s01 = _mm_add_sd(lo, _mm_unpackhi_pd(lo, lo));
        let s23 = _mm_add_sd(hi, _mm_unpackhi_pd(hi, hi));
        _mm_cvtsd_f64(_mm_add_sd(s01, s23))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn l2_squared_distance_avx2_fma(
        a: *const f32,
        b: *const f32,
        len: usize,
    ) -> f64 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= len {
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)));
            acc1 = _mm256_fmadd_ps(d1, d1, acc1);
            let d2 = _mm256_sub_ps(
                _mm256_loadu_ps(a.add(i + 16)),
                _mm256_loadu_ps(b.add(i + 16)),
            );
            acc2 = _mm256_fmadd_ps(d2, d2, acc2);
            let d3 = _mm256_sub_ps(
                _mm256_loadu_ps(a.add(i + 24)),
                _mm256_loadu_ps(b.add(i + 24)),
            );
            acc3 = _mm256_fmadd_ps(d3, d3, acc3);
            i += 32;
        }
        let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while i + 8 <= len {
            let d = _mm256_sub_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
            acc = _mm256_fmadd_ps(d, d, acc);
            i += 8;
        }
        let mut sum = hsum256_ps(acc);
        while i < len {
            let diff = a.add(i).read_unaligned() - b.add(i).read_unaligned();
            sum += diff * diff;
            i += 1;
        }
        sum as f64
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn inner_product_avx2_fma(a: *const f32, b: *const f32, len: usize) -> f64 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 8)),
                _mm256_loadu_ps(b.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 16)),
                _mm256_loadu_ps(b.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 24)),
                _mm256_loadu_ps(b.add(i + 24)),
                acc3,
            );
            i += 32;
        }
        let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while i + 8 <= len {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc);
            i += 8;
        }
        let mut sum = hsum256_ps(acc);
        while i < len {
            sum += a.add(i).read_unaligned() * b.add(i).read_unaligned();
            i += 1;
        }
        sum as f64
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn cosine_distance_avx2_fma(a: *const f32, b: *const f32, len: usize) -> f64 {
        let mut d0 = _mm256_setzero_ps();
        let mut d1 = _mm256_setzero_ps();
        let mut na0 = _mm256_setzero_ps();
        let mut na1 = _mm256_setzero_ps();
        let mut nb0 = _mm256_setzero_ps();
        let mut nb1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= len {
            let va0 = _mm256_loadu_ps(a.add(i));
            let vb0 = _mm256_loadu_ps(b.add(i));
            d0 = _mm256_fmadd_ps(va0, vb0, d0);
            na0 = _mm256_fmadd_ps(va0, va0, na0);
            nb0 = _mm256_fmadd_ps(vb0, vb0, nb0);
            let va1 = _mm256_loadu_ps(a.add(i + 8));
            let vb1 = _mm256_loadu_ps(b.add(i + 8));
            d1 = _mm256_fmadd_ps(va1, vb1, d1);
            na1 = _mm256_fmadd_ps(va1, va1, na1);
            nb1 = _mm256_fmadd_ps(vb1, vb1, nb1);
            i += 16;
        }
        let mut dv = _mm256_add_ps(d0, d1);
        let mut nav = _mm256_add_ps(na0, na1);
        let mut nbv = _mm256_add_ps(nb0, nb1);
        while i + 8 <= len {
            let va = _mm256_loadu_ps(a.add(i));
            let vb = _mm256_loadu_ps(b.add(i));
            dv = _mm256_fmadd_ps(va, vb, dv);
            nav = _mm256_fmadd_ps(va, va, nav);
            nbv = _mm256_fmadd_ps(vb, vb, nbv);
            i += 8;
        }
        let mut dot = hsum256_ps(dv);
        let mut na = hsum256_ps(nav);
        let mut nb = hsum256_ps(nbv);
        while i < len {
            let va = a.add(i).read_unaligned();
            let vb = b.add(i).read_unaligned();
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
            i += 1;
        }
        cosine_finalize(dot, na, nb)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn l1_distance_avx2(a: *const f32, b: *const f32, len: usize) -> f64 {
        let sign_mask = _mm256_set1_ps(-0.0_f32);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= len {
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
            acc0 = _mm256_add_ps(acc0, _mm256_andnot_ps(sign_mask, d0));
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)));
            acc1 = _mm256_add_ps(acc1, _mm256_andnot_ps(sign_mask, d1));
            let d2 = _mm256_sub_ps(
                _mm256_loadu_ps(a.add(i + 16)),
                _mm256_loadu_ps(b.add(i + 16)),
            );
            acc2 = _mm256_add_ps(acc2, _mm256_andnot_ps(sign_mask, d2));
            let d3 = _mm256_sub_ps(
                _mm256_loadu_ps(a.add(i + 24)),
                _mm256_loadu_ps(b.add(i + 24)),
            );
            acc3 = _mm256_add_ps(acc3, _mm256_andnot_ps(sign_mask, d3));
            i += 32;
        }
        let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while i + 8 <= len {
            let d = _mm256_sub_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
            acc = _mm256_add_ps(acc, _mm256_andnot_ps(sign_mask, d));
            i += 8;
        }
        let mut sum = hsum256_ps(acc);
        while i < len {
            let diff = a.add(i).read_unaligned() - b.add(i).read_unaligned();
            sum += diff.abs();
            i += 1;
        }
        sum as f64
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn l2_norm_avx2_fma(a: *const f32, len: usize) -> f64 {
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 16 <= len {
            let v0 = _mm256_cvtps_pd(_mm_loadu_ps(a.add(i)));
            acc0 = _mm256_fmadd_pd(v0, v0, acc0);
            let v1 = _mm256_cvtps_pd(_mm_loadu_ps(a.add(i + 4)));
            acc1 = _mm256_fmadd_pd(v1, v1, acc1);
            let v2 = _mm256_cvtps_pd(_mm_loadu_ps(a.add(i + 8)));
            acc2 = _mm256_fmadd_pd(v2, v2, acc2);
            let v3 = _mm256_cvtps_pd(_mm_loadu_ps(a.add(i + 12)));
            acc3 = _mm256_fmadd_pd(v3, v3, acc3);
            i += 16;
        }
        let mut acc = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
        while i + 4 <= len {
            let v = _mm256_cvtps_pd(_mm_loadu_ps(a.add(i)));
            acc = _mm256_fmadd_pd(v, v, acc);
            i += 4;
        }
        let mut sum = hsum256_pd(acc);
        while i < len {
            let v = a.add(i).read_unaligned() as f64;
            sum += v * v;
            i += 1;
        }
        sum.sqrt()
    }
}

pub trait VectorFloat32Encoder: NumberEncoder {
    fn write_vector_float32(&mut self, data: VectorFloat32Ref<'_>) -> Result<()> {
        if !cfg!(target_endian = "little") {
            return Err(box_err!("VectorFloat32 only support Little Endian"));
        }

        self.write_u32_le(data.len() as u32)?;
        self.write_bytes(data.value)?;

        Ok(())
    }
}

impl std::fmt::Display for VectorFloat32Ref<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[")?;
        let mut is_first = true;
        for i in 0..self.len() {
            if is_first {
                write!(f, "{}", self.index(i))?;
                is_first = false;
            } else {
                write!(f, ",{}", self.index(i))?;
            }
        }
        write!(f, "]")?;
        Ok(())
    }
}

impl std::fmt::Debug for VectorFloat32Ref<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_with_offset(vals: &[f32], offset: usize) -> Vec<u8> {
        let mut buf = vec![0xA5u8; offset + vals.len() * F32_SIZE + 7];
        let src: &[u8] = bytemuck::cast_slice(vals);
        buf[offset..offset + src.len()].copy_from_slice(src);
        buf
    }

    fn assert_close(label: &str, got: f64, expected: f64, rel_tol: f64, abs_tol: f64) {
        if expected.is_nan() {
            assert!(got.is_nan(), "{label}: expected NaN, got {got}");
            return;
        }
        if expected.is_infinite() {
            assert_eq!(got, expected, "{label}: Inf mismatch");
            return;
        }
        let diff = (got - expected).abs();
        let limit = abs_tol.max(rel_tol * expected.abs().max(got.abs()));
        assert!(
            diff <= limit,
            "{label}: got={got:.10e}, expected={expected:.10e}, diff={diff:.3e} > limit={limit:.3e}"
        );
    }

    #[test]
    fn test_distance_dimensions_and_unaligned() {
        // Cover empty, scalar-only (<8), single-vector (8..15), 2-vector (16..31),
        // 4-vector unrolled (32+), and realistic embedding dimensions at every
        // byte misalignment offset 0..4.
        let dims = [
            0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 39, 45, 48, 63, 64, 65,
            127, 128, 129, 384, 784,
        ];
        let mut state = 0x5EED_CAFE_1234_5678u64;
        let mut next_f32 = || -> f32 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let u = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
            (u as f32) / ((1u32 << 24) as f32) * 4.0 - 2.0
        };

        for &dim in &dims {
            let a_vals: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
            let b_vals: Vec<f32> = (0..dim).map(|_| next_f32()).collect();

            for offset in 0..F32_SIZE {
                let a_buf = pack_with_offset(&a_vals, offset);
                let b_buf = pack_with_offset(&b_vals, (offset + 1) % F32_SIZE);
                let a = VectorFloat32Ref::new(&a_buf[offset..offset + dim * F32_SIZE]).unwrap();
                let b_off = (offset + 1) % F32_SIZE;
                let b = VectorFloat32Ref::new(&b_buf[b_off..b_off + dim * F32_SIZE]).unwrap();

                let tag = format!("dim={dim}, offset={offset}");
                assert_close(
                    &format!("l2_sq {tag}"),
                    a.l2_squared_distance(b).unwrap(),
                    a.l2_squared_distance_scalar(b),
                    1e-5,
                    1e-5,
                );
                assert_close(
                    &format!("l2 {tag}"),
                    a.l2_distance(b).unwrap(),
                    a.l2_squared_distance_scalar(b).sqrt(),
                    1e-5,
                    1e-5,
                );
                assert_close(
                    &format!("ip {tag}"),
                    a.inner_product(b).unwrap(),
                    a.inner_product_scalar(b),
                    1e-4,
                    1e-4,
                );
                assert_close(
                    &format!("cosine {tag}"),
                    a.cosine_distance(b).unwrap(),
                    a.cosine_distance_scalar(b),
                    1e-5,
                    1e-5,
                );
                assert_close(
                    &format!("l1 {tag}"),
                    a.l1_distance(b).unwrap(),
                    a.l1_distance_scalar(b),
                    1e-5,
                    1e-5,
                );
                assert_close(
                    &format!("l2_norm {tag}"),
                    a.l2_norm(),
                    a.l2_norm_scalar(),
                    1e-13,
                    1e-13,
                );
            }
        }
    }

    #[test]
    fn test_distance_exact_dyadic_and_edge_cases() {
        // Exact integer/dyadic vectors where SIMD and scalar have zero rounding error.
        let dim = 45usize;
        let a_vals: Vec<f32> = (0..dim)
            .map(|i| {
                if i % 2 == 0 {
                    (i % 7) as f32
                } else {
                    -((i % 5) as f32)
                }
            })
            .collect();
        let b_vals: Vec<f32> = (0..dim)
            .map(|i| {
                if i % 3 == 0 {
                    -((i % 4) as f32)
                } else {
                    (i % 6) as f32
                }
            })
            .collect();
        let a = VectorFloat32Ref::from_f32(&a_vals).unwrap();
        let b = VectorFloat32Ref::from_f32(&b_vals).unwrap();

        let expected_l2_sq: f64 = a_vals
            .iter()
            .zip(&b_vals)
            .map(|(&x, &y)| ((x - y) as f64).powi(2))
            .sum();
        let expected_ip: f64 = a_vals
            .iter()
            .zip(&b_vals)
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum();
        let expected_l1: f64 = a_vals
            .iter()
            .zip(&b_vals)
            .map(|(&x, &y)| ((x - y) as f64).abs())
            .sum();
        let expected_norm: f64 = a_vals
            .iter()
            .map(|&x| (x as f64).powi(2))
            .sum::<f64>()
            .sqrt();

        assert_eq!(a.l2_squared_distance(b).unwrap(), expected_l2_sq);
        assert_eq!(a.l2_distance(b).unwrap(), expected_l2_sq.sqrt());
        assert_eq!(a.inner_product(b).unwrap(), expected_ip);
        assert_eq!(a.l1_distance(b).unwrap(), expected_l1);
        assert_eq!(a.l2_norm(), expected_norm);

        // Identical, opposite, orthogonal, zero, and negative-zero vectors.
        assert_eq!(a.l2_squared_distance(a).unwrap(), 0.0);
        assert_eq!(a.l1_distance(a).unwrap(), 0.0);
        assert_close(
            "cosine identical",
            a.cosine_distance(a).unwrap(),
            0.0,
            0.0,
            1e-6,
        );

        let neg_a_vals: Vec<f32> = a_vals.iter().map(|&x| -x).collect();
        let neg_a = VectorFloat32Ref::from_f32(&neg_a_vals).unwrap();
        assert_close(
            "cosine opposite",
            a.cosine_distance(neg_a).unwrap(),
            2.0,
            0.0,
            1e-6,
        );

        let zero_vals = vec![0.0_f32; dim];
        let neg_zero_vals = vec![-0.0_f32; dim];
        let zeros = VectorFloat32Ref::from_f32(&zero_vals).unwrap();
        let neg_zeros = VectorFloat32Ref::from_f32(&neg_zero_vals).unwrap();
        assert!(a.cosine_distance(zeros).unwrap().is_nan());
        assert!(zeros.cosine_distance(zeros).unwrap().is_nan());
        assert_eq!(zeros.l2_norm(), 0.0);
        assert_eq!(neg_zeros.l1_distance(zeros).unwrap(), 0.0);
        assert_eq!(neg_zeros.l2_squared_distance(zeros).unwrap(), 0.0);

        let mut orth_a = vec![0.0_f32; 40];
        let mut orth_b = vec![0.0_f32; 40];
        for i in 0..20 {
            orth_a[i] = 1.0;
            orth_b[20 + i] = 1.0;
        }
        let oa = VectorFloat32Ref::from_f32(&orth_a).unwrap();
        let ob = VectorFloat32Ref::from_f32(&orth_b).unwrap();
        assert_eq!(oa.inner_product(ob).unwrap(), 0.0);
        assert_eq!(oa.cosine_distance(ob).unwrap(), 1.0);

        // Overflow behavior matches upstream f32 accumulation.
        let big_pos_vals = vec![3e38_f32; 40];
        let big_neg_vals = vec![-3e38_f32; 40];
        let big_pos = VectorFloat32Ref::from_f32(&big_pos_vals).unwrap();
        let big_neg = VectorFloat32Ref::from_f32(&big_neg_vals).unwrap();
        assert_eq!(big_pos.l2_distance(big_neg).unwrap(), f64::INFINITY);
        assert_eq!(big_pos.inner_product(big_pos).unwrap(), f64::INFINITY);
        assert_eq!(big_pos.l1_distance(big_neg).unwrap(), f64::INFINITY);
        assert!(big_pos.cosine_distance(big_pos).unwrap().is_nan());
        assert!(big_pos.l2_norm().is_finite());

        // Dimension mismatch errors.
        let short = VectorFloat32Ref::from_f32(&[1.0, 2.0]).unwrap();
        a.l2_squared_distance(short).unwrap_err();
        a.l2_distance(short).unwrap_err();
        a.inner_product(short).unwrap_err();
        a.cosine_distance(short).unwrap_err();
        a.l1_distance(short).unwrap_err();
    }

    #[test]
    fn test_nan_inf() {
        let v = VectorFloat32::from_f32(vec![1.0, f32::NAN]);
        v.unwrap_err();

        let v = VectorFloat32::from_f32(vec![1.0, f32::INFINITY]);
        v.unwrap_err();

        let v = VectorFloat32::from_f32(vec![1.0, f32::NEG_INFINITY]);
        v.unwrap_err();

        let v = VectorFloat32Ref::from_f32(&[1.0, f32::NAN]);
        v.unwrap_err();

        let v = VectorFloat32Ref::from_f32(&[1.0, f32::INFINITY]);
        v.unwrap_err();

        let v = VectorFloat32Ref::from_f32(&[1.0, f32::NEG_INFINITY]);
        v.unwrap_err();
    }

    #[test]
    fn test_to_string() {
        let v = VectorFloat32::from_f32(vec![1.0, 2.0]).unwrap();
        assert_eq!("[1,2]", v.to_string());

        let v = VectorFloat32::from_f32(vec![1.1, 2.2]).unwrap();
        assert_eq!("[1.1,2.2]", v.to_string());

        let v = VectorFloat32::from_f32(vec![]).unwrap();
        assert_eq!("[]", v.to_string());
    }

    #[test]
    fn test_input_length() {
        let buf: Vec<u8> = vec![
            0xcd, 0xcc, 0x8c, 0x3f, // Element 1 = 0x3f8ccccd
            0xcd, 0xcc, 0x0c, 0x40, // Element 2 = 0x400ccccd
            0xcd, 0xcc, 0x0c,
        ];
        let v = VectorFloat32Ref::new(&buf[..]);
        v.unwrap_err();

        let buf: Vec<u8> = vec![
            0xcd, 0xcc, 0x8c, 0x3f, // Element 1 = 0x3f8ccccd
            0xcd, 0xcc, 0x0c, 0x40, // Element 2 = 0x400ccccd
            0xcd, 0xcc, 0x0c, 0x40,
        ];
        let v = VectorFloat32Ref::new(&buf[..]);
        v.unwrap();
    }

    #[test]
    fn test_compare() {
        let v1 = VectorFloat32::from_f32(vec![1.0, 2.0]).unwrap();
        let v2 = VectorFloat32::from_f32(vec![1.1, 2.2]).unwrap();
        assert!(v1 < v2);

        let v3 = VectorFloat32::from_f32(vec![1.0, 2.0]).unwrap();
        assert!(v1 == v3);

        let v4 = VectorFloat32::from_f32(vec![0.3, 0.4]).unwrap();
        assert!(v1 > v4);

        let v4 = VectorFloat32::from_f32(vec![1.0]).unwrap();
        assert!(v1 > v4);

        let v5 = VectorFloat32::from_f32(vec![1.0, 2.0, 0.5]).unwrap();
        assert!(v1 < v5);
    }

    #[test]
    fn test_encode() {
        let v = VectorFloat32::from_f32(vec![1.1, 2.2]).unwrap();
        let mut encoded = Vec::new();

        encoded.write_vector_float32(v.as_ref()).unwrap();
        assert_eq!(
            encoded,
            vec![
                0x02, 0x00, 0x00, 0x00, // Length = 0x02
                0xcd, 0xcc, 0x8c, 0x3f, // Element 1 = 0x3f8ccccd
                0xcd, 0xcc, 0x0c, 0x40, // Element 2 = 0x400ccccd
            ]
        );
        assert_eq!(v.as_ref().encoded_len(), 12);
    }

    #[test]
    fn test_decode() {
        let buf: Vec<u8> = vec![
            0x02, 0x00, 0x00, 0x00, // Length = 0x02
            0xcd, 0xcc, 0x8c, 0x3f, // Element 1 = 0x3f8ccccd
            0xcd, 0xcc, 0x0c, 0x40, // Element 2 = 0x400ccccd
            0xff, // Remaining dummy data
        ];

        let mut buf_slice = &buf[..];

        let v = buf_slice.read_vector_float32_ref().unwrap();

        assert_eq!(v.len(), 2);
        assert_eq!(v.to_string(), "[1.1,2.2]");

        assert_eq!(buf_slice.len(), 1);
        assert_eq!(buf_slice, &[0xff]);

        buf_slice.read_vector_float32_ref().unwrap_err();
        assert_eq!(buf_slice.len(), 1);
        assert_eq!(buf_slice, &[0xff]);

        buf_slice = &[];
        let v = buf_slice.read_vector_float32_ref().unwrap();
        assert_eq!(v.len(), 0);
        assert_eq!(v.to_string(), "[]");
        let mut encode_buf = Vec::new();
        encode_buf.write_vector_float32(v).unwrap();
        assert_eq!(encode_buf, vec![0x00, 0x00, 0x00, 0x00]);
    }
}
