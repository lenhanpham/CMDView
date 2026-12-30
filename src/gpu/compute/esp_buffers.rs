//! Cached, storage-budget-partitioned GPU buffers for McMurchie-Davidson ESP evaluation.

use crate::chem::esp::EspEvaluator;
use crate::gpu::bytes::{slice_as_bytes, PodBytes};
use crate::gpu::compute::device::ComputeDevice;
use crate::gpu::compute::stream::{fits_storage, upload_storage};
use std::ops::Range;

const MAX_GPU_L_SUM: usize = 12;

// Estimated nanoseconds per pair-point for ChunkPlanner chunk 0.
// Calibrated from Mesa llvmpipe --release timings (bench_compute_phases + bench_esp_lo_vs_hi)
// divided by a 25.0x HW-GPU factor, separating (l_sum + 1)^2 recurrence overhead from linear term loops.
const ESP_LO_SEED_NS_PER_PAIR_L2: f64 = 0.08;
const ESP_LO_SEED_NS_PER_TERM: f64 = 0.38;
const ESP_HI_SEED_NS_PER_PAIR_L2: f64 = 0.65;
const ESP_HI_SEED_NS_PER_TERM: f64 = 0.65;

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuNucleus {
    pos_q: [f32; 4],
}

unsafe impl PodBytes for GpuNucleus {}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuHermitePair {
    p_gamma: [f32; 4],
    meta: [u32; 4],
}

unsafe impl PodBytes for GpuHermitePair {}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuHermiteTerm {
    index: u32,
    weight: f32,
}

unsafe impl PodBytes for GpuHermiteTerm {}

/// Return the total angular order `t + u + v` corresponding to dense Hermite index `hi`.
#[inline]
pub(crate) fn hermite_ord(hi: u16) -> usize {
    let mut ord = 0usize;
    while (hi as usize) >= (ord + 1) * (ord + 2) * (ord + 3) / 6 {
        ord += 1;
    }
    ord
}

/// One self-contained GPU batch of ESP Hermite pairs (exclusively `lo` or `hi`) with rebased terms.
pub(crate) struct EspPairBatch {
    pub(crate) pairs: wgpu::Buffer,
    pub(crate) terms: wgpu::Buffer,
    pub(crate) range: Range<usize>,
    pub(crate) hi: bool,
    pub(crate) seed_cost: f64,
}

/// Uploaded nucleus buffer paired with one or more budget-fitting ESP pair batches.
pub(crate) struct EspGpuBuffers {
    pub(crate) batches: Vec<EspPairBatch>,
    pub(crate) nuclei: wgpu::Buffer,
    pub(crate) n_nuc: u32,
}

impl EspGpuBuffers {
    /// Return storage bind-group entries (`binding = 2, 3, 4`) for `batch` and `self.nuclei`.
    pub(crate) fn bindings<'a>(&'a self, batch: &'a EspPairBatch) -> [wgpu::BindGroupEntry<'a>; 3] {
        [
            wgpu::BindGroupEntry {
                binding: 2,
                resource: self.nuclei.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: batch.pairs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: batch.terms.as_entire_binding(),
            },
        ]
    }

    /// Pack and upload `eval` into nucleus + partitioned `lo`/`hi` pair batches fitting `dev.storage_budget()`.
    pub(crate) fn build(dev: &ComputeDevice, eval: &EspEvaluator) -> Result<Self, String> {
        let budget = dev.storage_budget();
        let pair_stride = std::mem::size_of::<GpuHermitePair>() as u64;
        let term_stride = std::mem::size_of::<GpuHermiteTerm>() as u64;

        let mut nuclei: Vec<GpuNucleus> = eval
            .nuc_coords
            .iter()
            .zip(&eval.nuc_charges)
            .map(|(r, &q)| GpuNucleus {
                pos_q: [r[0] as f32, r[1] as f32, r[2] as f32, q as f32],
            })
            .collect();
        let n_nuc = nuclei.len() as u32;
        if nuclei.is_empty() {
            nuclei.push(GpuNucleus { pos_q: [0.0; 4] });
        }
        let nuc_bytes = (slice_as_bytes(&nuclei).len() as u64).max(16);
        fits_storage(nuc_bytes, budget)?;

        let n_pairs = eval.pairs.len();
        let n_lo = eval.n_lo.min(n_pairs);
        let single_pair_bytes = pair_stride.max(16);
        for (pair_idx, pr) in eval.pairs.iter().enumerate() {
            if pr.l_sum > MAX_GPU_L_SUM {
                return Err(format!(
                    "ESP shell-pair l_sum={} exceeds GPU limit {MAX_GPU_L_SUM}",
                    pr.l_sum
                ));
            }
            let expected_hi = pair_idx >= n_lo;
            if (pr.l_sum > 8) != expected_hi {
                return Err(format!(
                    "ESP pair {pair_idx} l_sum={} violates lo/hi partition (n_lo={n_lo})",
                    pr.l_sum
                ));
            }
            fits_storage(single_pair_bytes, budget)?;
            let single_term_bytes = (pr.term_count as u64)
                .checked_mul(term_stride)
                .ok_or("ESP term buffer byte size overflow")?
                .max(16);
            fits_storage(single_term_bytes, budget)?;
        }

        let nuclei_buf = upload_storage(dev, slice_as_bytes(&nuclei), "ESP Nuclei")?;

        let mut batches = Vec::new();
        if n_pairs == 0 {
            let dummy_pair = [GpuHermitePair {
                p_gamma: [0.0; 4],
                meta: [0; 4],
            }];
            let dummy_term = [GpuHermiteTerm {
                index: 0,
                weight: 0.0,
            }];
            let pairs = upload_storage(dev, slice_as_bytes(&dummy_pair), "ESP Pairs")?;
            let terms = upload_storage(dev, slice_as_bytes(&dummy_term), "ESP Terms")?;
            batches.push(EspPairBatch {
                pairs,
                terms,
                range: 0..0,
                hi: false,
                seed_cost: 1.0,
            });
            return Ok(Self {
                batches,
                nuclei: nuclei_buf,
                n_nuc,
            });
        }

        let mut flush = |pairs: &mut Vec<GpuHermitePair>,
                         terms: &mut Vec<GpuHermiteTerm>,
                         range: Range<usize>,
                         hi: bool,
                         cost: f64|
         -> Result<(), String> {
            if pairs.is_empty() {
                pairs.push(GpuHermitePair {
                    p_gamma: [0.0; 4],
                    meta: [0; 4],
                });
            }
            if terms.is_empty() {
                terms.push(GpuHermiteTerm {
                    index: 0,
                    weight: 0.0,
                });
            }
            let pairs_buf = upload_storage(dev, slice_as_bytes(pairs), "ESP Pairs")?;
            let terms_buf = upload_storage(dev, slice_as_bytes(terms), "ESP Terms")?;
            batches.push(EspPairBatch {
                pairs: pairs_buf,
                terms: terms_buf,
                range,
                hi,
                seed_cost: cost.max(1.0),
            });
            pairs.clear();
            terms.clear();
            Ok(())
        };

        for (seg_range, hi) in [(0..n_lo, false), (n_lo..n_pairs, true)] {
            if seg_range.is_empty() {
                continue;
            }
            let mut batch_pairs: Vec<GpuHermitePair> = Vec::new();
            let mut batch_terms: Vec<GpuHermiteTerm> = Vec::new();
            let mut batch_start = seg_range.start;
            let mut batch_cost = 0.0f64;

            for pair_idx in seg_range.clone() {
                let pr = &eval.pairs[pair_idx];
                let t_count = pr.term_count as usize;
                let next_pairs_bytes = ((batch_pairs.len() + 1) as u64)
                    .checked_mul(pair_stride)
                    .ok_or("ESP pair buffer byte size overflow")?
                    .max(16);
                let next_terms_bytes = ((batch_terms.len() + t_count) as u64)
                    .checked_mul(term_stride)
                    .ok_or("ESP term buffer byte size overflow")?
                    .max(16);
                if !batch_pairs.is_empty()
                    && (next_pairs_bytes > budget || next_terms_bytes > budget)
                {
                    flush(
                        &mut batch_pairs,
                        &mut batch_terms,
                        batch_start..pair_idx,
                        hi,
                        batch_cost,
                    )?;
                    batch_start = pair_idx;
                    batch_cost = 0.0;
                }

                let sqrt_2g = (2.0 * pr.gamma).sqrt();
                let mut pow_s2g = [1.0f64; MAX_GPU_L_SUM + 1];
                for ord in 1..=pr.l_sum {
                    pow_s2g[ord] = pow_s2g[ord - 1] * sqrt_2g;
                }
                let t_start = u32::try_from(batch_terms.len())
                    .map_err(|_| "ESP batch term count exceeds u32::MAX".to_string())?;
                let s = pr.term_start as usize;
                let e = s + t_count;
                for (&idx, &w) in eval.term_index[s..e].iter().zip(&eval.term_weight[s..e]) {
                    let ord = hermite_ord(idx);
                    batch_terms.push(GpuHermiteTerm {
                        index: idx as u32,
                        weight: (w * pow_s2g[ord]) as f32,
                    });
                }
                batch_pairs.push(GpuHermitePair {
                    p_gamma: [
                        pr.p[0] as f32,
                        pr.p[1] as f32,
                        pr.p[2] as f32,
                        pr.gamma as f32,
                    ],
                    meta: [t_start, pr.term_count, pr.l_sum as u32, 0],
                });
                let lp1 = (pr.l_sum + 1) as f64;
                let (ns_pair_l2, ns_term) = if hi {
                    (ESP_HI_SEED_NS_PER_PAIR_L2, ESP_HI_SEED_NS_PER_TERM)
                } else {
                    (ESP_LO_SEED_NS_PER_PAIR_L2, ESP_LO_SEED_NS_PER_TERM)
                };
                batch_cost += ns_pair_l2 * lp1 * lp1 + t_count as f64 * ns_term;
            }

            if !batch_pairs.is_empty() {
                flush(
                    &mut batch_pairs,
                    &mut batch_terms,
                    batch_start..seg_range.end,
                    hi,
                    batch_cost,
                )?;
            }
        }

        Ok(Self {
            batches,
            nuclei: nuclei_buf,
            n_nuc,
        })
    }
}
