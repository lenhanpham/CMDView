//! Cached, storage-budget-partitioned GPU buffers for McMurchie-Davidson ESP evaluation.

use crate::chem::esp::{
    EspEvaluator, NUM_ESP_TIERS, angular_tier, hermite_len, hermite_ord_u16, pack_term_index_ord,
};
use crate::chem::esp_local::cluster_gpu_m2l_meta;
use crate::chem::esp_multipole::MULTIPOLE_LEN;
use crate::chem::esp_tree::TREE_LEAF_MAX;
use crate::chem::probes::ProbeKind;
use crate::chem::screening::{ScreeningAccuracy, screening_budget};
use crate::gpu::bytes::{slice_as_bytes, PodBytes};
use crate::gpu::compute::device::ComputeDevice;
use crate::gpu::compute::stream::{fits_storage, upload_storage};
use std::f64::consts::PI;
use std::ops::{Deref, Range};
use std::sync::{Arc, Mutex};

const MAX_GPU_L_SUM: usize = 12;
pub(crate) const MAX_ESP_BATCH_BYTES: u64 = 64 << 20;
pub(crate) const MAX_ESP_CACHE_BYTES: u64 = 128 << 20;

// Per-tier estimated nanoseconds per pair-point for ChunkPlanner chunk 0.
// Calibrated from Mesa llvmpipe --release timings (bench_compute_phases + bench_esp_lo_vs_hi)
// divided by a 25.0x HW-GPU factor, separating (l_sum + 1)^2 recurrence overhead from linear term loops.
const ESP_TIER_SEED_NS_PER_PAIR_L2: [f64; NUM_ESP_TIERS] = [0.08, 0.12, 0.15, 0.58];
const ESP_TIER_SEED_NS_PER_TERM: [f64; NUM_ESP_TIERS] = [0.30, 0.38, 0.34, 0.50];

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GpuMultipoleNode {
    pub(crate) center_rfar: [f32; 4],
    pub(crate) nuc_charge: f32,
    pub(crate) max_ord: u32,
    pub(crate) moment_offset: u32,
    pub(crate) flags: u32,
}

unsafe impl PodBytes for GpuMultipoleNode {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GpuCluster {
    pub(crate) center_rfar: [f32; 4],
    pub(crate) escape_leaf: [u32; 4],
    pub(crate) moment_leaves: [u32; 4],
    pub(crate) m2l_a: [f32; 4],
    pub(crate) m2l_b: [f32; 4],
}

unsafe impl PodBytes for GpuCluster {}

/// Accuracy-dependent GPU cluster-tree buffers (`@binding(10)` and `@binding(11)`).
pub(crate) struct EspGpuTreeBuffers {
    pub(crate) clusters: wgpu::Buffer,
    pub(crate) cluster_moments: wgpu::Buffer,
    pub(crate) n_clusters: u32,
    pub(crate) sigma_bits: u32,
    pub(crate) m2l_v_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GpuHermitePair {
    pub(crate) p_gamma: [f32; 4],
    pub(crate) meta: [u32; 4],
}

unsafe impl PodBytes for GpuHermitePair {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GpuHermiteTerm {
    pub(crate) index_ord: u32,
    pub(crate) weight: f32,
}

unsafe impl PodBytes for GpuHermiteTerm {}

/// Partition descriptor for a contiguous slice of near-field pairs within one angular tier.
#[derive(Clone, Debug)]
pub(crate) struct EspPartitionSpec {
    pub(crate) tier: usize,
    pub(crate) pair_range: Range<usize>,
    pub(crate) node_range: Range<u32>,
    pub(crate) pair_bytes: u64,
    pub(crate) term_bytes: u64,
    pub(crate) seed_cost: f64,
}

/// Uploaded GPU buffers for one angular-tiered near-field ESP partition with rebased term offsets.
pub(crate) struct EspTierBatch {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) spec: EspPartitionSpec,
    pub(crate) pairs: wgpu::Buffer,
    pub(crate) terms: wgpu::Buffer,
}

/// Borrowed cached tier batch or freshly uploaded streamed tier batch.
pub(crate) enum CowBatch<'a> {
    Borrowed(&'a EspTierBatch),
    Owned(EspTierBatch),
}

impl AsRef<EspTierBatch> for CowBatch<'_> {
    fn as_ref(&self) -> &EspTierBatch {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }
}

impl Deref for CowBatch<'_> {
    type Target = EspTierBatch;

    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}

/// Static multipole moment/range buffers and lazily refreshed accuracy-dependent node headers.
pub(crate) struct EspGpuNodeBuffers {
    pub(crate) moments: wgpu::Buffer,
    pub(crate) node_tier_ranges: wgpu::Buffer,
    pub(crate) n_nodes: u32,
    cached_nodes: Mutex<Option<(ScreeningAccuracy, bool, Arc<wgpu::Buffer>)>>,
    cached_trees: Mutex<Vec<(ScreeningAccuracy, bool, Arc<EspGpuTreeBuffers>)>>,
}

/// Bounded-VRAM GPU plan for multipole + angular-tiered near-field ESP evaluation.
/// Caches all tier batches when total footprint `<= dev.esp_cache_ceiling()`, otherwise streams
/// individual `<= 64 MiB` partitions on demand.
pub(crate) struct EspGpuPlan {
    pub(crate) node_bufs: EspGpuNodeBuffers,
    pub(crate) partitions: Vec<EspPartitionSpec>,
    cached_batches: Option<Vec<EspTierBatch>>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) total_bytes: u64,
    #[cfg(test)]
    test_partition_uploads: std::sync::atomic::AtomicUsize,
}

fn compute_node_range(eval: &EspEvaluator, tier: usize, pair_range: &Range<usize>) -> Range<u32> {
    let mut first: Option<u32> = None;
    let mut last = 0u32;
    for (nid, node) in eval.multipole.nodes.iter().enumerate() {
        let (ts, te) = node.tier_ranges[tier];
        let ts = ts as usize;
        let te = te as usize;
        if ts < te && ts < pair_range.end && te > pair_range.start {
            let nid_u32 = nid as u32;
            if first.is_none() {
                first = Some(nid_u32);
            }
            last = nid_u32;
        }
    }
    match first {
        Some(f) => f..(last + 1),
        None => 0..0,
    }
}

#[inline]
pub(crate) const fn is_dense_esp_tier(tier: usize) -> bool {
    tier < NUM_ESP_TIERS
}

fn pack_and_upload_partition(
    dev: &ComputeDevice,
    eval: &EspEvaluator,
    spec: &EspPartitionSpec,
) -> Result<EspTierBatch, String> {
    let n_pairs = spec.pair_range.len();
    let mut pairs = Vec::with_capacity(n_pairs.max(1));
    let terms_buf = if is_dense_esp_tier(spec.tier) {
        let mut weights: Vec<f32> = Vec::new();
        for pair_idx in spec.pair_range.clone() {
            let pr = &eval.pairs[pair_idx];
            let dense_len = hermite_len(pr.l_sum);
            let t_count = pr.term_count as usize;
            let sqrt_2g = (2.0 * pr.gamma).sqrt();
            let mut pow_s2g = [1.0f64; MAX_GPU_L_SUM + 1];
            for ord in 1..=pr.l_sum {
                pow_s2g[ord] = pow_s2g[ord - 1] * sqrt_2g;
            }
            let w_start = u32::try_from(weights.len())
                .map_err(|_| "ESP partition dense weight count exceeds u32::MAX".to_string())?;
            let base = weights.len();
            weights.resize(base + dense_len, 0.0f32);
            let s = pr.term_start as usize;
            let e = s + t_count;
            for (&idx, &w) in eval.term_index[s..e].iter().zip(&eval.term_weight[s..e]) {
                let hi = idx as usize;
                debug_assert!(hi < dense_len);
                let ord = hermite_ord_u16(idx) as usize;
                weights[base + hi] = (w * pow_s2g[ord]) as f32;
            }
            let asymp_f0_pref = (0.5 * (PI / pr.gamma).sqrt()) as f32;
            pairs.push(GpuHermitePair {
                p_gamma: [
                    pr.p[0] as f32,
                    pr.p[1] as f32,
                    pr.p[2] as f32,
                    pr.gamma as f32,
                ],
                meta: [
                    w_start,
                    dense_len as u32,
                    pr.l_sum as u32,
                    asymp_f0_pref.to_bits(),
                ],
            });
        }
        if weights.is_empty() {
            weights.push(0.0);
        }
        upload_storage(dev, slice_as_bytes(&weights), "ESP Tier Dense Weights")?
    } else {
        let mut terms = Vec::new();
        for pair_idx in spec.pair_range.clone() {
            let pr = &eval.pairs[pair_idx];
            let t_count = pr.term_count as usize;
            let sqrt_2g = (2.0 * pr.gamma).sqrt();
            let mut pow_s2g = [1.0f64; MAX_GPU_L_SUM + 1];
            for ord in 1..=pr.l_sum {
                pow_s2g[ord] = pow_s2g[ord - 1] * sqrt_2g;
            }
            let t_start = u32::try_from(terms.len())
                .map_err(|_| "ESP partition term count exceeds u32::MAX".to_string())?;
            let s = pr.term_start as usize;
            let e = s + t_count;
            for (&idx, &w) in eval.term_index[s..e].iter().zip(&eval.term_weight[s..e]) {
                let ord = hermite_ord_u16(idx);
                terms.push(GpuHermiteTerm {
                    index_ord: pack_term_index_ord(idx, ord),
                    weight: (w * pow_s2g[ord as usize]) as f32,
                });
            }
            let asymp_f0_pref = (0.5 * (PI / pr.gamma).sqrt()) as f32;
            pairs.push(GpuHermitePair {
                p_gamma: [
                    pr.p[0] as f32,
                    pr.p[1] as f32,
                    pr.p[2] as f32,
                    pr.gamma as f32,
                ],
                meta: [
                    t_start,
                    pr.term_count,
                    pr.l_sum as u32,
                    asymp_f0_pref.to_bits(),
                ],
            });
        }
        if terms.is_empty() {
            terms.push(GpuHermiteTerm {
                index_ord: 0,
                weight: 0.0,
            });
        }
        upload_storage(dev, slice_as_bytes(&terms), "ESP Tier Terms")?
    };
    if pairs.is_empty() {
        pairs.push(GpuHermitePair {
            p_gamma: [0.0; 4],
            meta: [0; 4],
        });
    }
    let pairs_buf = upload_storage(dev, slice_as_bytes(&pairs), "ESP Tier Pairs")?;
    Ok(EspTierBatch {
        spec: spec.clone(),
        pairs: pairs_buf,
        terms: terms_buf,
    })
}

impl EspGpuPlan {
    /// Plan angular-tiered near-field partitions and upload static multipole buffers.
    /// Pre-uploads all tier batches when total footprint `<= dev.esp_cache_ceiling()`,
    /// otherwise enters streamed mode to keep VRAM bounded at `<= 64 MiB` per partition.
    pub(crate) fn build(dev: &ComputeDevice, eval: &EspEvaluator) -> Result<Self, String> {
        let budget = dev.storage_budget();
        let part_budget = budget.min(MAX_ESP_BATCH_BYTES);
        let node_stride = std::mem::size_of::<GpuMultipoleNode>() as u64;
        let pair_stride = std::mem::size_of::<GpuHermitePair>() as u64;
        let term_stride = std::mem::size_of::<GpuHermiteTerm>() as u64;

        let n_nodes_usize = eval.multipole.nodes.len();
        let n_nodes = u32::try_from(n_nodes_usize)
            .map_err(|_| "ESP multipole node count exceeds u32::MAX".to_string())?;
        let node_bytes = (n_nodes_usize.max(1) as u64)
            .checked_mul(node_stride)
            .ok_or("ESP node buffer byte size overflow")?
            .max(16);
        fits_storage(node_bytes, budget)?;

        let moments_vec: Vec<f32> = if n_nodes_usize == 0 {
            vec![0.0f32; 4]
        } else {
            let mut v = Vec::with_capacity(
                n_nodes_usize
                    .checked_mul(MULTIPOLE_LEN)
                    .ok_or("ESP multipole moment count overflow")?,
            );
            for node in &eval.multipole.nodes {
                for &m in &node.moments {
                    v.push(m as f32);
                }
            }
            v
        };
        let moments_bytes = (slice_as_bytes(&moments_vec).len() as u64).max(16);
        fits_storage(moments_bytes, budget)?;

        let tier_ranges_vec: Vec<[u32; 2]> = if n_nodes_usize == 0 {
            vec![[0u32; 2]; NUM_ESP_TIERS]
        } else {
            let mut v = Vec::with_capacity(
                n_nodes_usize
                    .checked_mul(NUM_ESP_TIERS)
                    .ok_or("ESP node tier range count overflow")?,
            );
            for node in &eval.multipole.nodes {
                for &(ts, te) in &node.tier_ranges {
                    v.push([ts, te]);
                }
            }
            v
        };
        let tier_ranges_bytes = (slice_as_bytes(&tier_ranges_vec).len() as u64).max(16);
        fits_storage(tier_ranges_bytes, budget)?;

        let n_pairs = eval.pairs.len();
        let mut prev_off = 0usize;
        for &off in &eval.tier_offsets {
            if off < prev_off || off > n_pairs {
                return Err(format!(
                    "ESP tier_offsets invalid (offset {off} after {prev_off} for {n_pairs} pairs)"
                ));
            }
            prev_off = off;
        }
        if eval.tier_offsets[NUM_ESP_TIERS] != n_pairs {
            return Err(format!(
                "ESP tier_offsets end {} does not match pair count {n_pairs}",
                eval.tier_offsets[NUM_ESP_TIERS]
            ));
        }

        let single_pair_bytes = pair_stride.max(16);
        let mut partitions = Vec::new();
        for tier in 0..NUM_ESP_TIERS {
            let seg = eval.tier_offsets[tier]..eval.tier_offsets[tier + 1];
            if seg.is_empty() {
                continue;
            }
            let dense_tier = is_dense_esp_tier(tier);
            let elem_stride = if dense_tier {
                std::mem::size_of::<f32>() as u64
            } else {
                term_stride
            };
            let ns_pair_l2 = ESP_TIER_SEED_NS_PER_PAIR_L2[tier];
            let ns_term = ESP_TIER_SEED_NS_PER_TERM[tier];

            let mut part_start = seg.start;
            let mut part_pairs = 0usize;
            let mut part_terms = 0usize;
            let mut part_cost = 0.0f64;

            for pair_idx in seg.clone() {
                let pr = &eval.pairs[pair_idx];
                if pr.l_sum > MAX_GPU_L_SUM {
                    return Err(format!(
                        "ESP shell-pair l_sum={} exceeds GPU limit {MAX_GPU_L_SUM}",
                        pr.l_sum
                    ));
                }
                if angular_tier(pr.l_sum) != tier {
                    return Err(format!(
                        "ESP pair {pair_idx} l_sum={} violates tier {tier} partition",
                        pr.l_sum
                    ));
                }
                fits_storage(single_pair_bytes, budget)?;
                let elem_count = if dense_tier {
                    hermite_len(pr.l_sum)
                } else {
                    pr.term_count as usize
                };
                let single_term_bytes = (elem_count as u64)
                    .checked_mul(elem_stride)
                    .ok_or("ESP term buffer byte size overflow")?
                    .max(16);
                fits_storage(single_term_bytes, budget)?;

                let next_pair_bytes = ((part_pairs + 1) as u64)
                    .checked_mul(pair_stride)
                    .ok_or("ESP pair buffer byte size overflow")?
                    .max(16);
                let next_term_bytes = ((part_terms + elem_count) as u64)
                    .checked_mul(elem_stride)
                    .ok_or("ESP term buffer byte size overflow")?
                    .max(16);

                let combined_bytes = next_pair_bytes.saturating_add(next_term_bytes);
                if part_pairs > 0
                    && (next_pair_bytes > part_budget
                        || next_term_bytes > part_budget
                        || combined_bytes > MAX_ESP_BATCH_BYTES)
                {
                    let pair_range = part_start..pair_idx;
                    let pair_bytes = (part_pairs as u64 * pair_stride).max(16);
                    let term_bytes = (part_terms as u64 * elem_stride).max(16);
                    partitions.push(EspPartitionSpec {
                        tier,
                        node_range: compute_node_range(eval, tier, &pair_range),
                        pair_range,
                        pair_bytes,
                        term_bytes,
                        seed_cost: part_cost.max(1.0),
                    });
                    part_start = pair_idx;
                    part_pairs = 0;
                    part_terms = 0;
                    part_cost = 0.0;
                }

                part_pairs += 1;
                part_terms += elem_count;
                let lp1 = (pr.l_sum + 1) as f64;
                part_cost += ns_pair_l2 * lp1 * lp1 + (pr.term_count as f64) * ns_term;
            }

            if part_pairs > 0 {
                let pair_range = part_start..seg.end;
                let pair_bytes = (part_pairs as u64 * pair_stride).max(16);
                let term_bytes = (part_terms as u64 * elem_stride).max(16);
                partitions.push(EspPartitionSpec {
                    tier,
                    node_range: compute_node_range(eval, tier, &pair_range),
                    pair_range,
                    pair_bytes,
                    term_bytes,
                    seed_cost: part_cost.max(1.0),
                });
            }
        }

        let mut total_bytes = node_bytes
            .saturating_add(moments_bytes)
            .saturating_add(tier_ranges_bytes);
        for spec in &partitions {
            total_bytes = total_bytes
                .saturating_add(spec.pair_bytes)
                .saturating_add(spec.term_bytes);
        }

        let moments = upload_storage(dev, slice_as_bytes(&moments_vec), "ESP Multipole Moments")?;
        let node_tier_ranges = upload_storage(
            dev,
            slice_as_bytes(&tier_ranges_vec),
            "ESP Node Tier Ranges",
        )?;

        let cached_batches = if total_bytes <= dev.esp_cache_ceiling() {
            let mut batches = Vec::with_capacity(partitions.len());
            for spec in &partitions {
                batches.push(pack_and_upload_partition(dev, eval, spec)?);
            }
            Some(batches)
        } else {
            None
        };

        Ok(Self {
            node_bufs: EspGpuNodeBuffers {
                moments,
                node_tier_ranges,
                n_nodes,
                cached_nodes: Mutex::new(None),
                cached_trees: Mutex::new(Vec::new()),
            },
            partitions,
            cached_batches,
            total_bytes,
            #[cfg(test)]
            test_partition_uploads: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Returns `true` when near-field partitions are uploaded one at a time on demand.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_streamed(&self) -> bool {
        self.cached_batches.is_none()
    }

    /// Return the GPU multipole node header buffer with `r_far` evaluated for
    /// `(acc, force_direct_all)`, refreshing only the 32-byte headers on accuracy changes.
    pub(crate) fn nodes_buffer(
        &self,
        dev: &ComputeDevice,
        eval: &EspEvaluator,
        acc: ScreeningAccuracy,
        force_direct_all: bool,
    ) -> Result<Arc<wgpu::Buffer>, String> {
        {
            let guard = self
                .node_bufs
                .cached_nodes
                .lock()
                .map_err(|_| "ESP node cache mutex poisoned".to_string())?;
            if let Some((c_acc, c_direct, buf)) = guard.as_ref()
                && *c_acc == acc
                && *c_direct == force_direct_all
            {
                return Ok(Arc::clone(buf));
            }
        }

        let n_active = eval.multipole.n_active_approx;
        let nodes: Vec<GpuMultipoleNode> = if eval.multipole.nodes.is_empty() {
            vec![GpuMultipoleNode {
                center_rfar: [0.0; 4],
                nuc_charge: 0.0,
                max_ord: u32::MAX,
                moment_offset: 0,
                flags: 0,
            }]
        } else {
            eval.multipole
                .nodes
                .iter()
                .enumerate()
                .map(|(node_idx, node)| GpuMultipoleNode {
                    center_rfar: [
                        node.center[0] as f32,
                        node.center[1] as f32,
                        node.center[2] as f32,
                        node.r_far(acc, n_active, force_direct_all),
                    ],
                    nuc_charge: node.nuc_charge as f32,
                    max_ord: node.max_ord.map_or(u32::MAX, u32::from),
                    moment_offset: (node_idx * MULTIPOLE_LEN) as u32,
                    flags: 0,
                })
                .collect()
        };
        let buf = Arc::new(upload_storage(
            dev,
            slice_as_bytes(&nodes),
            "ESP Multipole Nodes",
        )?);
        let mut guard = self
            .node_bufs
            .cached_nodes
            .lock()
            .map_err(|_| "ESP node cache mutex poisoned".to_string())?;
        *guard = Some((acc, force_direct_all, Arc::clone(&buf)));
        Ok(buf)
    }

    /// Return cached GPU cluster-tree buffers (`@binding(10)` & `@binding(11)`) for `(acc, enable_tree)`.
    /// When `!enable_tree`, `Exact`, empty, or exceeding `storage_budget`, `n_clusters == 0` selects
    /// the flat per-node multipole scan without failing budget-clamped plans.
    pub(crate) fn tree_buffers(
        &self,
        dev: &ComputeDevice,
        eval: &EspEvaluator,
        acc: ScreeningAccuracy,
        enable_tree: bool,
    ) -> Result<Arc<EspGpuTreeBuffers>, String> {
        let eff_enable =
            enable_tree && acc != ScreeningAccuracy::Exact && !eval.multipole.nodes.is_empty();
        {
            let guard = self
                .node_bufs
                .cached_trees
                .lock()
                .map_err(|_| "ESP tree cache mutex poisoned".to_string())?;
            if let Some((_, _, bufs)) = guard
                .iter()
                .find(|(c_acc, c_en, _)| *c_acc == acc && *c_en == eff_enable)
            {
                return Ok(Arc::clone(bufs));
            }
        }

        let make_dummy = || -> Result<EspGpuTreeBuffers, String> {
            let dummy_cl = [GpuCluster {
                center_rfar: [0.0; 4],
                escape_leaf: [1, 0, 0, 1 | (255 << 8)],
                moment_leaves: [0; 4],
                m2l_a: [f32::INFINITY, f32::INFINITY, 0.0, 0.0],
                m2l_b: [0.0; 4],
            }];
            let dummy_mom = [0.0f32; MULTIPOLE_LEN];
            let clusters = upload_storage(dev, slice_as_bytes(&dummy_cl), "ESP Clusters Dummy")?;
            let cluster_moments =
                upload_storage(dev, slice_as_bytes(&dummy_mom), "ESP Cluster Moments Dummy")?;
            Ok(EspGpuTreeBuffers {
                clusters,
                cluster_moments,
                n_clusters: 0,
                sigma_bits: 0,
                m2l_v_offset: 0,
            })
        };

        let built = if !eff_enable {
            make_dummy()?
        } else {
            let tree = eval.cluster_tree(acc);
            let n_cl = tree.clusters.len();
            let n_sentinels = tree.direct_nodes.len().div_ceil(TREE_LEAF_MAX);
            let total_cl = n_cl + n_sentinels;
            if total_cl == 0 {
                make_dummy()?
            } else {
                let cl_bytes = (total_cl * std::mem::size_of::<GpuCluster>()) as u64;
                let mom_elems = (n_cl.max(1)) * MULTIPOLE_LEN;
                let mom_bytes = (mom_elems * std::mem::size_of::<f32>()) as u64;
                let budget = dev.storage_budget();
                if fits_storage(cl_bytes, budget).is_err()
                    || fits_storage(mom_bytes, budget).is_err()
                {
                    make_dummy()?
                } else {
                    let total_budget = screening_budget(acc, ProbeKind::Esp);
                    let total_weight = eval
                        .multipole
                        .n_active_approx
                        .max(eval.multipole.nodes.len())
                        .max(1) as f64;
                    let sigma = total_budget / total_weight;
                    let mut gpu_clusters = Vec::with_capacity(total_cl);
                    let mut gpu_moments = Vec::with_capacity(mom_elems);
                    for (ci, cl) in tree.clusters.iter().enumerate() {
                        let (leaf0, leaf1, leaf2, leaf3) = if cl.is_leaf {
                            let s = cl.first_leaf as usize;
                            let e = s + cl.leaf_count as usize;
                            let ls = &tree.leaf_nodes[s..e];
                            (
                                ls.first().copied().unwrap_or(0),
                                ls.get(1).copied().unwrap_or(0),
                                ls.get(2).copied().unwrap_or(0),
                                ls.get(3).copied().unwrap_or(0),
                            )
                        } else {
                            (cl.first_leaf, 0, 0, 0)
                        };
                        let max_ord_u32 = cl.max_ord.map_or(255u32, u32::from);
                        let flags = u32::from(cl.is_leaf) | (max_ord_u32 << 8);
                        let (m2l_a, m2l_b) = cluster_gpu_m2l_meta(cl, total_budget);
                        gpu_clusters.push(GpuCluster {
                            center_rfar: [
                                cl.center[0] as f32,
                                cl.center[1] as f32,
                                cl.center[2] as f32,
                                cl.r_far,
                            ],
                            escape_leaf: [cl.escape, leaf0, cl.leaf_count, flags],
                            moment_leaves: [(ci * MULTIPOLE_LEN) as u32, leaf1, leaf2, leaf3],
                            m2l_a,
                            m2l_b,
                        });
                        gpu_moments.extend(cl.moments.iter().map(|&v| v as f32));
                    }
                    if gpu_moments.is_empty() {
                        gpu_moments.resize(MULTIPOLE_LEN, 0.0);
                    }
                    for chunk in tree.direct_nodes.chunks(TREE_LEAF_MAX) {
                        let idx = gpu_clusters.len() as u32;
                        gpu_clusters.push(GpuCluster {
                            center_rfar: [0.0, 0.0, 0.0, f32::INFINITY],
                            escape_leaf: [
                                idx + 1,
                                chunk[0],
                                chunk.len() as u32,
                                1u32 | (255u32 << 8),
                            ],
                            moment_leaves: [
                                0,
                                chunk.get(1).copied().unwrap_or(0),
                                chunk.get(2).copied().unwrap_or(0),
                                chunk.get(3).copied().unwrap_or(0),
                            ],
                            m2l_a: [f32::INFINITY, f32::INFINITY, 0.0, 0.0],
                            m2l_b: [0.0; 4],
                        });
                    }
                    let v_base_elems = gpu_moments.len();
                    let extra_v_elems =
                        gpu_clusters.len() * 2 + eval.multipole.nodes.len() * 8;
                    let total_mom_bytes =
                        ((v_base_elems + extra_v_elems) * std::mem::size_of::<f32>()) as u64;
                    let m2l_v_offset = if tree.cluster_v_bounds.len() == n_cl
                        && tree.node_v_bounds.len() == eval.multipole.nodes.len()
                        && v_base_elems >= 2
                        && fits_storage(total_mom_bytes, budget).is_ok()
                    {
                        gpu_moments.reserve(extra_v_elems);
                        for ci in 0..gpu_clusters.len() {
                            let cb = tree.cluster_v_bounds.get(ci).copied().unwrap_or([0.0, 0.0]);
                            gpu_moments.extend_from_slice(&cb);
                        }
                        for nb in &tree.node_v_bounds {
                            gpu_moments.extend_from_slice(nb);
                        }
                        v_base_elems as u32
                    } else {
                        1
                    };
                    let clusters =
                        upload_storage(dev, slice_as_bytes(&gpu_clusters), "ESP Clusters")?;
                    let cluster_moments = upload_storage(
                        dev,
                        slice_as_bytes(&gpu_moments),
                        "ESP Cluster Moments",
                    )?;
                    EspGpuTreeBuffers {
                        clusters,
                        cluster_moments,
                        n_clusters: gpu_clusters.len() as u32,
                        sigma_bits: (sigma as f32).to_bits(),
                        m2l_v_offset,
                    }
                }
            }
        };

        let arc = Arc::new(built);
        let mut guard = self
            .node_bufs
            .cached_trees
            .lock()
            .map_err(|_| "ESP tree cache mutex poisoned".to_string())?;
        if let Some((_, _, existing)) = guard
            .iter()
            .find(|(c_acc, c_en, _)| *c_acc == acc && *c_en == eff_enable)
        {
            return Ok(Arc::clone(existing));
        }
        guard.push((acc, eff_enable, Arc::clone(&arc)));
        Ok(arc)
    }

    /// Borrow the resident cached tier batches when `!self.is_streamed()`.
    pub(crate) fn cached_batches(&self) -> Option<&[EspTierBatch]> {
        self.cached_batches.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn reset_test_partition_uploads(&self) {
        self.test_partition_uploads
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn test_partition_uploads(&self) -> usize {
        self.test_partition_uploads
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Borrow cached partition `idx` when resident, or pack and upload it on demand when streamed.
    pub(crate) fn batch_for(
        &self,
        dev: &ComputeDevice,
        eval: &EspEvaluator,
        idx: usize,
    ) -> Result<CowBatch<'_>, String> {
        let Some(spec) = self.partitions.get(idx) else {
            return Err(format!(
                "ESP partition index {idx} out of bounds (len {})",
                self.partitions.len()
            ));
        };
        if let Some(batches) = &self.cached_batches {
            Ok(CowBatch::Borrowed(&batches[idx]))
        } else {
            #[cfg(test)]
            self.test_partition_uploads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(CowBatch::Owned(pack_and_upload_partition(dev, eval, spec)?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::basis::{Orbital, Shell, ShellConvention, Spin, Wavefunction};
    use crate::chem::Atom;
    use crate::chem::esp::NUM_ESP_TIERS;
    use crate::chem::screening::ScreeningAccuracy;
    use std::sync::Arc;

    fn sample_esp_eval() -> Arc<EspEvaluator> {
        let coords = vec![[0.0, 0.0, 0.0], [1.4, 0.2, -0.1]];
        let shells = vec![
            Shell::new(coords[0], 0, true, ShellConvention::Fchk, vec![5.0, 1.2, 0.3], &[0.4, 0.4, 0.2], true, true),
            Shell::new(coords[0], 1, true, ShellConvention::Fchk, vec![2.5, 0.7], &[0.5, 0.5], true, true),
            Shell::new(coords[0], 2, true, ShellConvention::Fchk, vec![1.1], &[1.0], true, true),
            Shell::new(coords[1], 0, true, ShellConvention::Fchk, vec![3.2, 0.8], &[0.6, 0.4], true, true),
            Shell::new(coords[1], 1, true, ShellConvention::Fchk, vec![1.6, 0.4], &[0.5, 0.5], true, true),
        ];
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        let wf = Wavefunction {
            atoms: vec![
                Atom { s: "C".into(), p: [0.0; 3] },
                Atom { s: "O".into(), p: [1.4, 0.2, -0.1] },
            ],
            coords_bohr: coords,
            nuclear_charges: vec![6.0, 8.0],
            shells,
            nbf,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.5,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs: (0..nbf).map(|i| ((i as f64 + 1.0) * 0.73).sin() * 0.35).collect(),
            }],
            densities: Vec::new(),
        };
        let dm = wf.total_density_lower_tri().expect("density matrix");
        Arc::new(EspEvaluator::new(&wf, &dm))
    }

    #[test]
    fn esp_gpu_plan_switches_to_streamed_mode_above_cache_ceiling_and_refreshes_rfar() {
        assert_eq!(std::mem::size_of::<GpuMultipoleNode>(), 32);
        assert_eq!(std::mem::size_of::<GpuHermitePair>(), 32);
        assert_eq!(std::mem::size_of::<GpuHermiteTerm>(), 8);

        let allow_sw = std::env::var("CMDVIEW_ALLOW_SOFTWARE_GPU").is_ok_and(|v| v == "1");
        let Ok(dev) = ComputeDevice::open_headless(allow_sw) else {
            eprintln!("SKIP esp_gpu_plan_switches_to_streamed_mode_above_cache_ceiling_and_refreshes_rfar: no GPU");
            return;
        };
        let eval = sample_esp_eval();

        // 1. Default 128 MiB ceiling caches non-empty tier partitions.
        let plan = dev.esp_plan(&eval).expect("cached esp_plan");
        assert!(!plan.is_streamed());
        assert!(plan.total_bytes > 0);
        assert_eq!(dev.has_esp_cache(), 1);
        let plan2 = dev.esp_plan(&eval).expect("esp_plan cache hit");
        assert!(Arc::ptr_eq(&plan, &plan2));
        assert!(!plan.partitions.is_empty());
        for (i, spec) in plan.partitions.iter().enumerate() {
            assert!(spec.tier < NUM_ESP_TIERS);
            assert!(!spec.pair_range.is_empty());
            assert!(spec.pair_bytes <= MAX_ESP_BATCH_BYTES);
            assert!(spec.term_bytes <= MAX_ESP_BATCH_BYTES);
            assert!(spec.seed_cost > 0.0);
            for (nid, node) in eval.multipole.nodes.iter().enumerate() {
                let (ts, te) = node.tier_ranges[spec.tier];
                if ts < te && (ts as usize) < spec.pair_range.end && (te as usize) > spec.pair_range.start {
                    assert!(spec.node_range.contains(&(nid as u32)));
                }
            }
            let batch = plan.batch_for(&dev, &eval, i).expect("borrowed batch");
            assert!(matches!(batch, CowBatch::Borrowed(_)));
            assert_eq!(batch.spec.pair_range, spec.pair_range);
            assert!(batch.pairs.size() >= 16);
            assert!(batch.terms.size() >= 16);
        }

        // 2. Tight 256-byte cache ceiling forces streamed mode without failing.
        let dev_stream = ComputeDevice::open_headless(allow_sw)
            .expect("second compute device")
            .with_esp_cache_ceiling(256);
        let plan_s = dev_stream.esp_plan(&eval).expect("streamed esp_plan");
        assert!(plan_s.is_streamed());
        assert_eq!(plan_s.partitions.len(), plan.partitions.len());
        for (i, expected) in plan.partitions.iter().enumerate() {
            let batch = plan_s.batch_for(&dev_stream, &eval, i).expect("owned streamed batch");
            assert!(matches!(batch, CowBatch::Owned(_)));
            assert_eq!(batch.spec.pair_range, expected.pair_range);
        }

        // 3. Switching ScreeningAccuracy or force_direct_all refreshes node header buffer without rebuilding plan.
        let n_fast_1 = plan
            .nodes_buffer(&dev, &eval, ScreeningAccuracy::Fast, false)
            .expect("nodes Fast");
        let n_fast_2 = plan
            .nodes_buffer(&dev, &eval, ScreeningAccuracy::Fast, false)
            .expect("nodes Fast cached");
        assert!(Arc::ptr_eq(&n_fast_1, &n_fast_2));
        let n_exact = plan
            .nodes_buffer(&dev, &eval, ScreeningAccuracy::Exact, false)
            .expect("nodes Exact");
        assert!(!Arc::ptr_eq(&n_fast_1, &n_exact));
        let n_direct = plan
            .nodes_buffer(&dev, &eval, ScreeningAccuracy::Exact, true)
            .expect("nodes Exact direct");
        assert!(!Arc::ptr_eq(&n_exact, &n_direct));
        let n_direct_2 = plan
            .nodes_buffer(&dev, &eval, ScreeningAccuracy::Exact, true)
            .expect("nodes Exact direct cached");
        assert!(Arc::ptr_eq(&n_direct, &n_direct_2));
        assert!(Arc::ptr_eq(&plan, &dev.esp_plan(&eval).expect("same plan")));

        // 4. Empty evaluator builds cleanly with n_nodes == 0 and >= 16-byte dummy buffers.
        let empty_wf = Wavefunction {
            atoms: Vec::new(),
            coords_bohr: Vec::new(),
            nuclear_charges: Vec::new(),
            shells: Vec::new(),
            nbf: 0,
            n_alpha: 0,
            n_beta: 0,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };
        let empty_eval = Arc::new(EspEvaluator::new(&empty_wf, &[]));
        let empty_plan = EspGpuPlan::build(&dev, &empty_eval).expect("empty plan");
        assert_eq!(empty_plan.node_bufs.n_nodes, 0);
        assert!(empty_plan.partitions.is_empty());
        assert!(empty_plan.node_bufs.moments.size() >= 16);
        assert!(empty_plan.node_bufs.node_tier_ranges.size() >= 16);
        let empty_nodes = empty_plan
            .nodes_buffer(&dev, &empty_eval, ScreeningAccuracy::Standard, false)
            .expect("empty nodes buf");
        assert!(empty_nodes.size() >= 16);
    }
}
