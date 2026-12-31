// Screened GPU compute shader for electron / spin / post-SCF density evaluation on a 3D Bohr grid slab.
// Supports two entry points:
// - `cs_density_orbitals`: rho(r) = sum_occ w_k * psi_k(r)^2 (fast O(N_occ * N_near))
// - `cs_density_matrix`:   rho(r) = phi(r)^T P phi(r) from packed lower-triangular density matrix P (Kahan sum).

struct GridUniform {
    // [ox, oy, oz, slab_i0]
    origin_slab: vec4<f32>,
    ax0: vec4<f32>,
    ax1: vec4<f32>,
    ax2: vec4<f32>,
    // [slab_nx, ny, nz, n_shells]
    dims: vec4<u32>,
    // For `cs_density_orbitals`: [nbf, n_occ, share_bits, accumulate]
    // For `cs_density_matrix`:   [nbf, pair_budget_half_bits, shell_share_bits, flags]
    //   flags bit 0 = accumulate (unused by density matrix)
    //   flags bit 1 = local-matrix streaming mode (candidates carries bf_offsets; data_a/data_b are local)
    //   flags bit 2 = stats enabled (accumulate brick counts into stats_buf)
    info: vec4<u32>,
};

struct GpuShell {
    center_cutoff: vec4<f32>,
    info: vec4<u32>,
    // [G_A, K(l, pure, conv), 0.0, 0.0]
    bound: vec4<f32>,
};

struct GpuPrim {
    alpha: f32,
    coef: f32,
};

@group(0) @binding(0) var<uniform> u_grid: GridUniform;
@group(0) @binding(1) var<storage, read> shells: array<GpuShell>;
@group(0) @binding(2) var<storage, read> prims: array<GpuPrim>;
// For `cs_density_orbitals`: flattened `[n_occ * nbf]` MO coefficients; for `cs_density_matrix`: packed lower-tri P.
@group(0) @binding(3) var<storage, read> data_a: array<f32>;
// For `cs_density_orbitals`: `[n_occ]` occupation weights;
// For `cs_density_matrix`: full `pmax` (fast path) or `local_pmax` (local-matrix mode).
@group(0) @binding(4) var<storage, read> data_b: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_slab: array<f32>;
// For `cs_density_orbitals` / `cs_density_matrix` fast path: `[n_cand, cand_0..cand_{M-1}]`.
// For `cs_density_matrix` local-matrix mode: `[n_cand, cand_0..cand_{M-1}, bf_off_0..bf_off_{M-1}]`.
@group(0) @binding(6) var<storage, read> candidates: array<u32>;
// Optional stats buffer used by `cs_density_matrix` when `(u_grid.info.w & 4u) != 0u`:
// [bricks, retained_shells, near_pairs, retained_pairs].
@group(0) @binding(7) var<storage, read_write> stats_buf: array<atomic<u32>>;

const WG_SIZE: u32 = 64u;
const NEAR_CAP: u32 = 256u;
const TILE_CAP: u32 = 128u;
const OCC_BLOCK: u32 = 16u;

var<workgroup> wg_near: array<u32, 256>;
var<workgroup> wg_near_cand: array<u32, 256>;
var<workgroup> wg_s_bound: array<f32, 256>;
var<workgroup> wg_near_count: atomic<u32>;
var<workgroup> wg_count_uniform: u32;

fn aabb_min_dist(c: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    let dx = max(max(lo.x - c.x, c.x - hi.x), 0.0);
    let dy = max(max(lo.y - c.y, c.y - hi.y), 0.0);
    let dz = max(max(lo.z - c.z, c.z - hi.z), 0.0);
    return sqrt(dx * dx + dy * dy + dz * dz);
}

fn shell_passes_brick(sh: GpuShell, dist: f32, share: f32) -> bool {
    if (share < 0.0) {
        return true;
    }
    let ga = sh.bound.x;
    if (ga == 0.0) {
        return false;
    }
    if (share == 0.0) {
        return true;
    }
    let f32_max = 3.4028234e38;
    if (!(ga > 0.0 && ga <= f32_max)) {
        return true;
    }
    let k_ang = sh.bound.y;
    if (!(k_ang > 0.0 && k_ang <= f32_max)) {
        return true;
    }
    let scale = 1.0001 * ga * k_ang;
    if (!(scale > 0.0 && scale <= f32_max)) {
        return true;
    }

    let prim_start = sh.info.x;
    let prim_count = sh.info.y;
    let l = sh.info.w & 7u;
    let lf = f32(l);
    let dist2 = dist * dist;

    var rad_bound = 0.0;
    for (var p = 0u; p < prim_count; p = p + 1u) {
        let pr = prims[prim_start + p];
        let ca = abs(pr.coef);
        if (ca == 0.0) {
            continue;
        }
        let alpha = pr.alpha;
        if (!(ca <= f32_max) || !(alpha > 0.0 && alpha <= f32_max)) {
            return true;
        }
        var gl = 0.0;
        let arg = alpha * dist2;
        if (l == 0u) {
            gl = exp(-arg);
        } else if (2.0 * arg >= lf) {
            var d_pow = 1.0;
            for (var k = 0u; k < l; k = k + 1u) {
                d_pow = d_pow * dist;
            }
            if (d_pow <= 1.0e30 && arg <= 80.0) {
                gl = d_pow * exp(-arg);
            } else {
                gl = exp(lf * log(dist) - arg);
            }
        } else {
            let base = lf / (2.0 * alpha * 2.7182818);
            gl = pow(base, 0.5 * lf);
        }
        if (!(gl <= f32_max)) {
            return true;
        }
        rad_bound = rad_bound + ca * gl;
        if (scale * rad_bound > share) {
            return true;
        }
    }
    return scale * rad_bound > share;
}

fn eval_radial(prim_start: u32, prim_count: u32, r2: f32) -> f32 {
    var rad = 0.0;
    for (var p = 0u; p < prim_count; p = p + 1u) {
        let pr = prims[prim_start + p];
        let arg = pr.alpha * r2;
        if (arg < 40.0) {
            rad = rad + pr.coef * exp(-arg);
        }
    }
    return rad;
}

fn eval_shell_values(sh: GpuShell, dx: f32, dy: f32, dz: f32, rad: f32, out_v: ptr<function, array<f32, 15>>) -> u32 {
    let flags = sh.info.w;
    let l = flags & 7u;
    let pure = ((flags >> 3u) & 1u) != 0u;
    let conv = (flags >> 4u) & 3u;

    if (l == 0u) {
        (*out_v)[0] = rad;
        return 1u;
    }
    if (l == 1u) {
        (*out_v)[0] = dx * rad;
        (*out_v)[1] = dy * rad;
        (*out_v)[2] = dz * rad;
        return 3u;
    }
    let xx = dx * dx;
    let yy = dy * dy;
    let zz = dz * dz;
    if (l == 2u) {
        let s3 = 1.7320508;
        if (pure) {
            (*out_v)[0] = (zz - 0.5 * (xx + yy)) * rad;
            (*out_v)[1] = s3 * dx * dz * rad;
            (*out_v)[2] = s3 * dy * dz * rad;
            (*out_v)[3] = 0.5 * s3 * (xx - yy) * rad;
            (*out_v)[4] = s3 * dx * dy * rad;
            return 5u;
        } else {
            (*out_v)[0] = xx * rad;
            (*out_v)[1] = yy * rad;
            (*out_v)[2] = zz * rad;
            (*out_v)[3] = s3 * dx * dy * rad;
            (*out_v)[4] = s3 * dx * dz * rad;
            (*out_v)[5] = s3 * dy * dz * rad;
            return 6u;
        }
    }
    if (l == 3u) {
        if (pure) {
            let s6_4 = 0.61237244;
            let s15_2 = 1.9364917;
            let s15 = 3.8729833;
            let fg_sign = select(1.0, -1.0, conv == 2u);
            let s10_4 = 0.7905694 * fg_sign;
            let rxy2 = xx + yy;
            (*out_v)[0] = dz * (zz - 1.5 * rxy2) * rad;
            (*out_v)[1] = s6_4 * dx * (4.0 * zz - rxy2) * rad;
            (*out_v)[2] = s6_4 * dy * (4.0 * zz - rxy2) * rad;
            (*out_v)[3] = s15_2 * dz * (xx - yy) * rad;
            (*out_v)[4] = s15 * dx * dy * dz * rad;
            (*out_v)[5] = s10_4 * dx * (xx - 3.0 * yy) * rad;
            (*out_v)[6] = s10_4 * dy * (3.0 * xx - yy) * rad;
            return 7u;
        } else {
            let s5 = 2.236068;
            let s15 = 3.8729833;
            (*out_v)[0] = dx * xx * rad;
            (*out_v)[1] = dy * yy * rad;
            (*out_v)[2] = dz * zz * rad;
            (*out_v)[3] = s5 * dx * yy * rad;
            (*out_v)[4] = s5 * xx * dy * rad;
            (*out_v)[5] = s5 * xx * dz * rad;
            (*out_v)[6] = s5 * dx * zz * rad;
            (*out_v)[7] = s5 * dy * zz * rad;
            (*out_v)[8] = s5 * yy * dz * rad;
            (*out_v)[9] = s15 * dx * dy * dz * rad;
            return 10u;
        }
    }
    if (l == 4u) {
        let x3 = dx * xx;
        let y3 = dy * yy;
        let z3 = dz * zz;
        let x4 = xx * xx;
        let y4 = yy * yy;
        let z4 = zz * zz;
        if (pure) {
            let fg_sign = select(1.0, -1.0, conv == 2u);
            let s10_4 = 0.7905694;
            let s5_4 = 0.559017;
            let s5_2 = 1.118034;
            let s70_4 = 2.09165 * fg_sign;
            let s35_8 = 0.73951 * fg_sign;
            let s35_2 = 2.95804 * fg_sign;
            let rxy2 = xx + yy;
            (*out_v)[0] = (z4 - 3.0 * zz * rxy2 + 0.375 * (x4 + 2.0 * xx * yy + y4)) * rad;
            (*out_v)[1] = s10_4 * dx * dz * (4.0 * zz - 3.0 * rxy2) * rad;
            (*out_v)[2] = s10_4 * dy * dz * (4.0 * zz - 3.0 * rxy2) * rad;
            (*out_v)[3] = s5_4 * (xx - yy) * (6.0 * zz - rxy2) * rad;
            (*out_v)[4] = s5_2 * dx * dy * (6.0 * zz - rxy2) * rad;
            (*out_v)[5] = s70_4 * dx * dz * (xx - 3.0 * yy) * rad;
            (*out_v)[6] = s70_4 * dy * dz * (3.0 * xx - yy) * rad;
            (*out_v)[7] = s35_8 * (x4 - 6.0 * xx * yy + y4) * rad;
            (*out_v)[8] = s35_2 * dx * dy * (xx - yy) * rad;
            return 9u;
        } else {
            let s7 = 2.6457513;
            let s35_3 = 3.4156503;
            let s35 = 5.9160798;
            if (conv == 0u) {
                (*out_v)[ 0] = z4 * rad;
                (*out_v)[ 1] = s7 * dy * z3 * rad;
                (*out_v)[ 2] = s35_3 * yy * zz * rad;
                (*out_v)[ 3] = s7 * y3 * dz * rad;
                (*out_v)[ 4] = y4 * rad;
                (*out_v)[ 5] = s7 * dx * z3 * rad;
                (*out_v)[ 6] = s35 * dx * dy * zz * rad;
                (*out_v)[ 7] = s35 * dx * yy * dz * rad;
                (*out_v)[ 8] = s7 * dx * y3 * rad;
                (*out_v)[ 9] = s35_3 * xx * zz * rad;
                (*out_v)[10] = s35 * xx * dy * dz * rad;
                (*out_v)[11] = s35_3 * xx * yy * rad;
                (*out_v)[12] = s7 * x3 * dz * rad;
                (*out_v)[13] = s7 * x3 * dy * rad;
                (*out_v)[14] = x4 * rad;
            } else {
                (*out_v)[ 0] = x4 * rad;
                (*out_v)[ 1] = y4 * rad;
                (*out_v)[ 2] = z4 * rad;
                (*out_v)[ 3] = s7 * x3 * dy * rad;
                (*out_v)[ 4] = s7 * x3 * dz * rad;
                (*out_v)[ 5] = s7 * dx * y3 * rad;
                (*out_v)[ 6] = s7 * y3 * dz * rad;
                (*out_v)[ 7] = s7 * dx * z3 * rad;
                (*out_v)[ 8] = s7 * dy * z3 * rad;
                (*out_v)[ 9] = s35_3 * xx * yy * rad;
                (*out_v)[10] = s35_3 * xx * zz * rad;
                (*out_v)[11] = s35_3 * yy * zz * rad;
                (*out_v)[12] = s35 * xx * dy * dz * rad;
                (*out_v)[13] = s35 * dx * yy * dz * rad;
                (*out_v)[14] = s35 * dx * dy * zz * rad;
            }
            return 15u;
        }
    }
    if (l == 5u && pure) {
        let x4 = xx * xx;
        let y4 = yy * yy;
        let z4 = zz * zz;
        let rxy2 = xx + yy;
        let rxy4 = rxy2 * rxy2;
        let dxy = xx - yy;
        let q4 = x4 - 6.0 * xx * yy + y4;
        let fg_sign = select(1.0, -1.0, conv == 2u);
        let c1 = 0.48412292;
        let c2p = 2.5617377;
        let c2m = 5.1234756;
        let c3 = 0.5229125 * fg_sign;
        let c4p = 2.2185299 * fg_sign;
        let c4m = 8.8741198 * fg_sign;
        let c5 = 0.70156074;
        (*out_v)[ 0] = 0.125 * dz * (8.0 * z4 - 40.0 * zz * rxy2 + 15.0 * rxy4) * rad;
        (*out_v)[ 1] = c1 * dx * (8.0 * z4 - 12.0 * zz * rxy2 + rxy4) * rad;
        (*out_v)[ 2] = c1 * dy * (8.0 * z4 - 12.0 * zz * rxy2 + rxy4) * rad;
        (*out_v)[ 3] = c2p * dz * dxy * (2.0 * zz - rxy2) * rad;
        (*out_v)[ 4] = c2m * dx * dy * dz * (2.0 * zz - rxy2) * rad;
        (*out_v)[ 5] = c3 * dx * (xx - 3.0 * yy) * (8.0 * zz - rxy2) * rad;
        (*out_v)[ 6] = c3 * dy * (3.0 * xx - yy) * (8.0 * zz - rxy2) * rad;
        (*out_v)[ 7] = c4p * dz * q4 * rad;
        (*out_v)[ 8] = c4m * dx * dy * dz * dxy * rad;
        (*out_v)[ 9] = c5 * dx * (x4 - 10.0 * xx * yy + 5.0 * y4) * rad;
        (*out_v)[10] = c5 * dy * (5.0 * x4 - 10.0 * xx * yy + y4) * rad;
        return 11u;
    }
    if (l == 6u && pure) {
        let x4 = xx * xx;
        let y4 = yy * yy;
        let z4 = zz * zz;
        let x6 = x4 * xx;
        let y6 = y4 * yy;
        let z6 = z4 * zz;
        let rxy2 = xx + yy;
        let rxy4 = rxy2 * rxy2;
        let rxy6 = rxy4 * rxy2;
        let dxy = xx - yy;
        let q4 = x4 - 6.0 * xx * yy + y4;
        let fg_sign = select(1.0, -1.0, conv == 2u);
        let c1 = 0.57282197;
        let c2p = 0.45285553;
        let c2m = 0.90571105;
        let c3 = 0.90571105 * fg_sign;
        let c4p = 0.49607837 * fg_sign;
        let c4m = 1.9843135 * fg_sign;
        let c5 = 2.3268137;
        let c6p = 0.6716933;
        let c6m = 1.3433866;
        let p2 = 16.0 * z4 - 16.0 * zz * rxy2 + rxy4;
        (*out_v)[ 0] = 0.0625 * (16.0 * z6 - 120.0 * z4 * rxy2 + 90.0 * zz * rxy4 - 5.0 * rxy6) * rad;
        (*out_v)[ 1] = c1 * dx * dz * (8.0 * z4 - 20.0 * zz * rxy2 + 5.0 * rxy4) * rad;
        (*out_v)[ 2] = c1 * dy * dz * (8.0 * z4 - 20.0 * zz * rxy2 + 5.0 * rxy4) * rad;
        (*out_v)[ 3] = c2p * dxy * p2 * rad;
        (*out_v)[ 4] = c2m * dx * dy * p2 * rad;
        (*out_v)[ 5] = c3 * dx * dz * (xx - 3.0 * yy) * (8.0 * zz - 3.0 * rxy2) * rad;
        (*out_v)[ 6] = c3 * dy * dz * (3.0 * xx - yy) * (8.0 * zz - 3.0 * rxy2) * rad;
        (*out_v)[ 7] = c4p * q4 * (10.0 * zz - rxy2) * rad;
        (*out_v)[ 8] = c4m * dx * dy * dxy * (10.0 * zz - rxy2) * rad;
        (*out_v)[ 9] = c5 * dx * dz * (x4 - 10.0 * xx * yy + 5.0 * y4) * rad;
        (*out_v)[10] = c5 * dy * dz * (5.0 * x4 - 10.0 * xx * yy + y4) * rad;
        (*out_v)[11] = c6p * (x6 - 15.0 * x4 * yy + 15.0 * xx * y4 - y6) * rad;
        (*out_v)[12] = c6m * dx * dy * (3.0 * x4 - 10.0 * xx * yy + 3.0 * y4) * rad;
        return 13u;
    }
    return 0u;
}

fn eval_shell_into_psi(
    sh: GpuShell,
    d: vec3<f32>,
    rad: f32,
    b0: u32,
    b_cnt: u32,
    nbf: u32,
    psi: ptr<function, array<f32, 16>>,
    sh_vals: ptr<function, array<f32, 15>>,
) {
    let cnt = eval_shell_values(sh, d.x, d.y, d.z, rad, sh_vals);
    let bf0 = sh.info.z;
    for (var k = 0u; k < b_cnt; k = k + 1u) {
        let mo_base = (b0 + k) * nbf + bf0;
        var contrib = 0.0;
        for (var m = 0u; m < cnt; m = m + 1u) {
            contrib = contrib + data_a[mo_base + m] * (*sh_vals)[m];
        }
        (*psi)[k] = (*psi)[k] + contrib;
    }
}

@compute @workgroup_size(4, 4, 4)
fn cs_density_orbitals(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let slab_nx = u_grid.dims.x;
    let ny = u_grid.dims.y;
    let nz = u_grid.dims.z;
    let in_bounds = gid.x < slab_nx && gid.y < ny && gid.z < nz;

    // Clamp brick corner voxel indices so out-of-bounds threads never expand the brick AABB.
    let bx0 = wgid.x * 4u;
    let by0 = wgid.y * 4u;
    let bz0 = wgid.z * 4u;
    let bx1 = min(bx0 + 3u, max(slab_nx, 1u) - 1u);
    let by1 = min(by0 + 3u, max(ny, 1u) - 1u);
    let bz1 = min(bz0 + 3u, max(nz, 1u) - 1u);

    let slab_i0 = u_grid.origin_slab.w;
    let origin = u_grid.origin_slab.xyz;
    let ax0 = u_grid.ax0.xyz;
    let ax1 = u_grid.ax1.xyz;
    let ax2 = u_grid.ax2.xyz;

    // Enclose all 8 parallelepiped brick corners (supports skewed / non-orthogonal grids).
    var brick_lo = vec3<f32>(3.4028234e38);
    var brick_hi = vec3<f32>(-3.4028234e38);
    for (var cx = 0u; cx < 2u; cx = cx + 1u) {
        let fi = slab_i0 + f32(select(bx0, bx1, cx == 1u));
        for (var cy = 0u; cy < 2u; cy = cy + 1u) {
            let fj = f32(select(by0, by1, cy == 1u));
            for (var cz = 0u; cz < 2u; cz = cz + 1u) {
                let fk = f32(select(bz0, bz1, cz == 1u));
                let corner = origin + ax0 * fi + ax1 * fj + ax2 * fk;
                let pad = (abs(corner) + vec3<f32>(1.0)) * 1e-6;
                brick_lo = min(brick_lo, corner - pad);
                brick_hi = max(brick_hi, corner + pad);
            }
        }
    }

    let p = origin + ax0 * (slab_i0 + f32(gid.x)) + ax1 * f32(gid.y) + ax2 * f32(gid.z);
    let nbf = u_grid.info.x;
    let n_occ = u_grid.info.y;
    let share = bitcast<f32>(u_grid.info.z);
    let n_cand = candidates[0];

    var rho = 0.0;
    var comp = 0.0;
    var sh_vals: array<f32, 15>;
    var psi: array<f32, 16>;

    // All workgroupBarrier() calls stay in uniform control flow across all 64 invocations.
    if (n_cand <= NEAR_CAP) {
        if (lid == 0u) {
            atomicStore(&wg_near_count, 0u);
        }
        workgroupBarrier();

        for (var off = lid; off < n_cand; off = off + WG_SIZE) {
            let si = candidates[1u + off];
            let sh = shells[si];
            let d_brick = aabb_min_dist(sh.center_cutoff.xyz, brick_lo, brick_hi);
            if (shell_passes_brick(sh, d_brick, share)) {
                let slot = atomicAdd(&wg_near_count, 1u);
                wg_near[slot] = si;
            }
        }
        workgroupBarrier();

        if (in_bounds) {
            let near_n = atomicLoad(&wg_near_count);
            for (var b0 = 0u; b0 < n_occ; b0 = b0 + OCC_BLOCK) {
                let b_cnt = min(OCC_BLOCK, n_occ - b0);
                for (var k = 0u; k < OCC_BLOCK; k = k + 1u) {
                    psi[k] = 0.0;
                }
                for (var ni = 0u; ni < near_n; ni = ni + 1u) {
                    let sh = shells[wg_near[ni]];
                    let d = p - sh.center_cutoff.xyz;
                    let r2 = dot(d, d);
                    let rad = eval_radial(sh.info.x, sh.info.y, r2);
                    if (rad == 0.0) {
                        continue;
                    }
                    eval_shell_into_psi(sh, d, rad, b0, b_cnt, nbf, &psi, &sh_vals);
                }
                for (var k = 0u; k < b_cnt; k = k + 1u) {
                    let term = data_b[b0 + k] * psi[k] * psi[k];
                    let y = term - comp;
                    let t = rho + y;
                    comp = (t - rho) - y;
                    rho = t;
                }
            }
        }
    } else {
        // Multi-round screening per orbital block so wg_near never overflows when n_cand > NEAR_CAP.
        for (var b0 = 0u; b0 < n_occ; b0 = b0 + OCC_BLOCK) {
            let b_cnt = min(OCC_BLOCK, n_occ - b0);
            if (in_bounds) {
                for (var k = 0u; k < OCC_BLOCK; k = k + 1u) {
                    psi[k] = 0.0;
                }
            }
            var cand_base = 0u;
            loop {
                if (cand_base >= n_cand) {
                    break;
                }
                if (lid == 0u) {
                    atomicStore(&wg_near_count, 0u);
                }
                workgroupBarrier();

                let round_end = min(cand_base + NEAR_CAP, n_cand);
                let round_len = round_end - cand_base;
                for (var off = lid; off < round_len; off = off + WG_SIZE) {
                    let si = candidates[1u + cand_base + off];
                    let sh = shells[si];
                    let d_brick = aabb_min_dist(sh.center_cutoff.xyz, brick_lo, brick_hi);
                    if (shell_passes_brick(sh, d_brick, share)) {
                        let slot = atomicAdd(&wg_near_count, 1u);
                        wg_near[slot] = si;
                    }
                }
                workgroupBarrier();

                if (in_bounds) {
                    let near_n = atomicLoad(&wg_near_count);
                    for (var ni = 0u; ni < near_n; ni = ni + 1u) {
                        let sh = shells[wg_near[ni]];
                        let d = p - sh.center_cutoff.xyz;
                        let r2 = dot(d, d);
                        let rad = eval_radial(sh.info.x, sh.info.y, r2);
                        if (rad == 0.0) {
                            continue;
                        }
                        eval_shell_into_psi(sh, d, rad, b0, b_cnt, nbf, &psi, &sh_vals);
                    }
                }
                workgroupBarrier();
                cand_base = round_end;
            }
            if (in_bounds) {
                for (var k = 0u; k < b_cnt; k = k + 1u) {
                    let term = data_b[b0 + k] * psi[k] * psi[k];
                    let y = term - comp;
                    let t = rho + y;
                    comp = (t - rho) - y;
                    rho = t;
                }
            }
        }
    }

    if (in_bounds) {
        let out_idx = (gid.x * ny + gid.y) * nz + gid.z;
        if (u_grid.info.w != 0u) {
            out_slab[out_idx] = out_slab[out_idx] + rho;
        } else {
            out_slab[out_idx] = rho;
        }
    }
}

struct BrickCheck {
    passed: bool,
    s_bound: f32,
};

fn shell_passes_brick_dm(sh: GpuShell, dist: f32, share: f32, need_bound: bool) -> BrickCheck {
    let ga = sh.bound.x;
    if (ga == 0.0) {
        return BrickCheck(false, 0.0);
    }
    if (share == 0.0 && !need_bound) {
        return BrickCheck(true, -1.0);
    }
    let f32_max = 3.4028234e38;
    if (!(ga > 0.0 && ga <= f32_max)) {
        return BrickCheck(true, -1.0);
    }
    let k_ang = sh.bound.y;
    if (!(k_ang > 0.0 && k_ang <= f32_max)) {
        return BrickCheck(true, -1.0);
    }

    let prim_start = sh.info.x;
    let prim_count = sh.info.y;
    let l = sh.info.w & 7u;
    let lf = f32(l);
    let dist2 = dist * dist;

    // Sum over every primitive without early-exiting so s_bound stays a full upper bound for pair screening.
    var rad_bound = 0.0;
    for (var p = 0u; p < prim_count; p = p + 1u) {
        let pr = prims[prim_start + p];
        let ca = abs(pr.coef);
        if (ca == 0.0) {
            continue;
        }
        let alpha = pr.alpha;
        if (!(ca <= f32_max) || !(alpha > 0.0 && alpha <= f32_max)) {
            return BrickCheck(true, -1.0);
        }
        var gl = 0.0;
        let arg = alpha * dist2;
        if (l == 0u) {
            if (arg > 104.0) {
                gl = 0.0;
            } else {
                gl = exp(-arg);
            }
        } else if (2.0 * arg >= lf) {
            var d_pow = 1.0;
            for (var k = 0u; k < l; k = k + 1u) {
                d_pow = d_pow * dist;
            }
            if (d_pow <= 1.0e30 && arg <= 80.0) {
                gl = d_pow * exp(-arg);
            } else {
                let exponent = lf * log(dist) - arg;
                if (exponent < -104.0) {
                    gl = 0.0;
                } else {
                    gl = exp(exponent);
                }
            }
        } else {
            let base = lf / (2.0 * alpha * 2.7182818);
            gl = pow(base, 0.5 * lf);
        }
        if (!(gl >= 0.0 && gl <= f32_max)) {
            return BrickCheck(true, -1.0);
        }
        rad_bound = rad_bound + ca * gl;
    }

    let s_bound = 1.0001 * k_ang * rad_bound;
    if (!(s_bound >= 0.0 && s_bound <= f32_max)) {
        return BrickCheck(true, -1.0);
    }
    if (share <= 0.0) {
        return BrickCheck(true, s_bound);
    }
    let shell_est = 1.0001 * ga * s_bound;
    if (!(shell_est >= 0.0 && shell_est <= f32_max)) {
        return BrickCheck(true, s_bound);
    }
    return BrickCheck(shell_est > share, s_bound);
}

fn pair_passes(p_ab: f32, sym: f32, sa: f32, sb: f32, pair_share: f32) -> bool {
    if (p_ab == 0.0) {
        return false;
    }
    if (pair_share <= 0.0 || sa < 0.0 || sb < 0.0) {
        return true;
    }
    let est = sym * p_ab * sa * sb;
    return !(est <= pair_share);
}

fn shell_nbf_from_flags(flags: u32) -> u32 {
    let l = flags & 7u;
    let pure = ((flags >> 3u) & 1u) != 0u;
    if (pure) {
        return 2u * l + 1u;
    }
    return ((l + 1u) * (l + 2u)) / 2u;
}

fn shell_bf_offset(sh: GpuShell, cand_idx: u32, n_cand: u32, local_mode: bool) -> u32 {
    if (local_mode) {
        return candidates[1u + n_cand + cand_idx];
    }
    return sh.info.z;
}

fn pair_pmax(ca: u32, cb: u32, sa: u32, sb: u32, local_mode: bool) -> f32 {
    var hi = sa;
    var lo = sb;
    if (local_mode) {
        hi = max(ca, cb);
        lo = min(ca, cb);
    } else {
        hi = max(sa, sb);
        lo = min(sa, sb);
    }
    return data_b[(hi * (hi + 1u)) / 2u + lo];
}

fn eval_diag_block(bfa: u32, cnt_a: u32, va: ptr<function, array<f32, 15>>) -> f32 {
    var block = 0.0;
    for (var i = 0u; i < cnt_a; i = i + 1u) {
        let mu = bfa + i;
        let row = (mu * (mu + 1u)) / 2u;
        let vi = (*va)[i];
        var inner = 0.0;
        for (var j = 0u; j < i; j = j + 1u) {
            inner = inner + data_a[row + bfa + j] * (*va)[j];
        }
        block = block + vi * (data_a[row + mu] * vi + 2.0 * inner);
    }
    return block;
}

fn eval_off_diag_block(
    bfa: u32,
    cnt_a: u32,
    va: ptr<function, array<f32, 15>>,
    bfb: u32,
    cnt_b: u32,
    vb: ptr<function, array<f32, 15>>,
) -> f32 {
    var pair_sum = 0.0;
    if (bfa >= bfb) {
        for (var i = 0u; i < cnt_a; i = i + 1u) {
            let mu = bfa + i;
            let row = (mu * (mu + 1u)) / 2u;
            var inner = 0.0;
            for (var j = 0u; j < cnt_b; j = j + 1u) {
                inner = inner + data_a[row + bfb + j] * (*vb)[j];
            }
            pair_sum = pair_sum + (*va)[i] * inner;
        }
    } else {
        for (var i = 0u; i < cnt_b; i = i + 1u) {
            let mu = bfb + i;
            let row = (mu * (mu + 1u)) / 2u;
            var inner = 0.0;
            for (var j = 0u; j < cnt_a; j = j + 1u) {
                inner = inner + data_a[row + bfa + j] * (*va)[j];
            }
            pair_sum = pair_sum + (*vb)[i] * inner;
        }
    }
    return 2.0 * pair_sum;
}

@compute @workgroup_size(4, 4, 4)
fn cs_density_matrix(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let slab_nx = u_grid.dims.x;
    let ny = u_grid.dims.y;
    let nz = u_grid.dims.z;
    let in_bounds = gid.x < slab_nx && gid.y < ny && gid.z < nz;

    // Clamp brick corner voxel indices so out-of-bounds threads never expand the brick AABB.
    let bx0 = wgid.x * 4u;
    let by0 = wgid.y * 4u;
    let bz0 = wgid.z * 4u;
    let bx1 = min(bx0 + 3u, max(slab_nx, 1u) - 1u);
    let by1 = min(by0 + 3u, max(ny, 1u) - 1u);
    let bz1 = min(bz0 + 3u, max(nz, 1u) - 1u);

    let slab_i0 = u_grid.origin_slab.w;
    let origin = u_grid.origin_slab.xyz;
    let ax0 = u_grid.ax0.xyz;
    let ax1 = u_grid.ax1.xyz;
    let ax2 = u_grid.ax2.xyz;

    // Enclose all 8 parallelepiped brick corners (supports skewed / non-orthogonal grids).
    var brick_lo = vec3<f32>(3.4028234e38);
    var brick_hi = vec3<f32>(-3.4028234e38);
    for (var cx = 0u; cx < 2u; cx = cx + 1u) {
        let fi = slab_i0 + f32(select(bx0, bx1, cx == 1u));
        for (var cy = 0u; cy < 2u; cy = cy + 1u) {
            let fj = f32(select(by0, by1, cy == 1u));
            for (var cz = 0u; cz < 2u; cz = cz + 1u) {
                let fk = f32(select(bz0, bz1, cz == 1u));
                let corner = origin + ax0 * fi + ax1 * fj + ax2 * fk;
                let pad = (abs(corner) + vec3<f32>(1.0)) * 1e-6;
                brick_lo = min(brick_lo, corner - pad);
                brick_hi = max(brick_hi, corner + pad);
            }
        }
    }

    let p = origin + ax0 * (slab_i0 + f32(gid.x)) + ax1 * f32(gid.y) + ax2 * f32(gid.z);
    let pair_budget_half = bitcast<f32>(u_grid.info.y);
    let shell_share = bitcast<f32>(u_grid.info.z);
    let local_mode = (u_grid.info.w & 2u) != 0u;
    let stats_on = (u_grid.info.w & 4u) != 0u;
    let need_pair_bound = pair_budget_half > 0.0;
    let n_cand = candidates[0];

    // Scan ALL slab candidates once so cross-pairs spanning beyond NEAR_CAP are never dropped.
    // Both workgroupBarrier() calls stay in uniform control flow across all 64 invocations.
    if (lid == 0u) {
        atomicStore(&wg_near_count, 0u);
    }
    workgroupBarrier();

    for (var idx = lid; idx < n_cand; idx = idx + WG_SIZE) {
        let si = candidates[1u + idx];
        let sh = shells[si];
        let d_brick = aabb_min_dist(sh.center_cutoff.xyz, brick_lo, brick_hi);
        let chk = shell_passes_brick_dm(sh, d_brick, shell_share, need_pair_bound);
        if (chk.passed) {
            let slot = atomicAdd(&wg_near_count, 1u);
            if (slot < NEAR_CAP) {
                wg_near[slot] = si;
                wg_near_cand[slot] = idx;
                wg_s_bound[slot] = chk.s_bound;
            }
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        wg_count_uniform = atomicLoad(&wg_near_count);
    }
    let m = workgroupUniformLoad(&wg_count_uniform);
    // Sort retained near shells by global shell index so accumulation order is identical across
    // slab chunkings and workgroup scheduling orders.
    if (m > 1u && m <= NEAR_CAP) {
        if (lid == 0u) {
            var gap = m / 2u;
            loop {
                if (gap == 0u) {
                    break;
                }
                for (var i = gap; i < m; i = i + 1u) {
                    let key_sa = wg_near[i];
                    let key_cand = wg_near_cand[i];
                    let key_sb = wg_s_bound[i];
                    var j = i;
                    loop {
                        if (j < gap) {
                            break;
                        }
                        if (wg_near[j - gap] <= key_sa) {
                            break;
                        }
                        wg_near[j] = wg_near[j - gap];
                        wg_near_cand[j] = wg_near_cand[j - gap];
                        wg_s_bound[j] = wg_s_bound[j - gap];
                        j = j - gap;
                    }
                    wg_near[j] = key_sa;
                    wg_near_cand[j] = key_cand;
                    wg_s_bound[j] = key_sb;
                }
                gap = gap / 2u;
            }
        }
        workgroupBarrier();
    }
    let near_pairs_f = (f32(m) * f32(m + 1u)) * 0.5;
    let pair_share = select(
        0.0,
        pair_budget_half / (near_pairs_f * 1.0001),
        need_pair_bound && m > 0u,
    );

    var rho = 0.0;
    var comp = 0.0;
    var local_retained_pairs = 0u;
    var va_arr: array<f32, 15>;
    var vb_arr: array<f32, 15>;
    var phi_cache: array<f32, 64>;

    if (m <= NEAR_CAP) {
        if (in_bounds) {
            // Cache basis-function values for the first near shells fitting inside 64 floats.
            var k_cached = 0u;
            var cache_used = 0u;
            for (var ni = 0u; ni < m; ni = ni + 1u) {
                let sh = shells[wg_near[ni]];
                let nbf_s = shell_nbf_from_flags(sh.info.w);
                if (cache_used + nbf_s > 64u) {
                    break;
                }
                let d = p - sh.center_cutoff.xyz;
                let r2 = dot(d, d);
                let rad = eval_radial(sh.info.x, sh.info.y, r2);
                if (rad == 0.0) {
                    for (var j = 0u; j < nbf_s; j = j + 1u) {
                        phi_cache[cache_used + j] = 0.0;
                    }
                } else {
                    let cnt = eval_shell_values(sh, d.x, d.y, d.z, rad, &va_arr);
                    for (var j = 0u; j < cnt; j = j + 1u) {
                        phi_cache[cache_used + j] = va_arr[j];
                    }
                }
                cache_used = cache_used + nbf_s;
                k_cached = ni + 1u;
            }

            var off_a = 0u;
            for (var ia = 0u; ia < m; ia = ia + 1u) {
                let sa = wg_near[ia];
                let ca = wg_near_cand[ia];
                let s_a = wg_s_bound[ia];
                let sha = shells[sa];
                let cnt_a = shell_nbf_from_flags(sha.info.w);
                let cur_off_a = off_a;
                var nz_a = false;
                if (ia < k_cached) {
                    off_a = off_a + cnt_a;
                    for (var j = 0u; j < cnt_a; j = j + 1u) {
                        let v = phi_cache[cur_off_a + j];
                        va_arr[j] = v;
                        if (v != 0.0) {
                            nz_a = true;
                        }
                    }
                } else {
                    let da = p - sha.center_cutoff.xyz;
                    let rada = eval_radial(sha.info.x, sha.info.y, dot(da, da));
                    if (rada != 0.0) {
                        let _c = eval_shell_values(sha, da.x, da.y, da.z, rada, &va_arr);
                        nz_a = true;
                    }
                }

                if (!nz_a && !(stats_on && lid == 0u)) {
                    continue;
                }
                let bfa = shell_bf_offset(sha, ca, n_cand, local_mode);

                var off_b = 0u;
                for (var ib = 0u; ib <= ia; ib = ib + 1u) {
                    let sb = wg_near[ib];
                    let cb = wg_near_cand[ib];
                    let shb = shells[sb];
                    let cnt_b = shell_nbf_from_flags(shb.info.w);
                    let cur_off_b = off_b;
                    if (ib < k_cached) {
                        off_b = off_b + cnt_b;
                    }

                    let is_diag = ia == ib;
                    let sym = select(2.0, 1.0, is_diag);
                    let p_ab = pair_pmax(ca, cb, sa, sb, local_mode);
                    if (!pair_passes(p_ab, sym, s_a, wg_s_bound[ib], pair_share)) {
                        continue;
                    }
                    if (stats_on && lid == 0u) {
                        local_retained_pairs = local_retained_pairs + 1u;
                    }
                    if (!nz_a) {
                        continue;
                    }

                    var term = 0.0;
                    if (is_diag) {
                        term = eval_diag_block(bfa, cnt_a, &va_arr);
                    } else {
                        var nz_b = false;
                        if (ib < k_cached) {
                            for (var j = 0u; j < cnt_b; j = j + 1u) {
                                let v = phi_cache[cur_off_b + j];
                                vb_arr[j] = v;
                                if (v != 0.0) {
                                    nz_b = true;
                                }
                            }
                        } else {
                            let db = p - shb.center_cutoff.xyz;
                            let radb = eval_radial(shb.info.x, shb.info.y, dot(db, db));
                            if (radb != 0.0) {
                                let _c = eval_shell_values(shb, db.x, db.y, db.z, radb, &vb_arr);
                                nz_b = true;
                            }
                        }
                        if (!nz_b) {
                            continue;
                        }
                        let bfb = shell_bf_offset(shb, cb, n_cand, local_mode);
                        term = eval_off_diag_block(bfa, cnt_a, &va_arr, bfb, cnt_b, &vb_arr);
                    }

                    let y = term - comp;
                    let t = rho + y;
                    comp = (t - rho) - y;
                    rho = t;
                }
            }
        }
    } else {
        // Cooperative tiled fallback when > NEAR_CAP shells pass in one brick:
        // tile A uses wg_near[0..128) and tile B uses wg_near[128..256), screening each tile once
        // across the workgroup while keeping all barriers strictly uniform via workgroupUniformLoad.
        for (var ta = 0u; ta < n_cand; ta = ta + TILE_CAP) {
            let ta_len = min(TILE_CAP, n_cand - ta);
            if (lid == 0u) {
                atomicStore(&wg_near_count, 0u);
            }
            workgroupBarrier();

            for (var off = lid; off < ta_len; off = off + WG_SIZE) {
                let ca = ta + off;
                let si = candidates[1u + ca];
                let sh = shells[si];
                let d_brick = aabb_min_dist(sh.center_cutoff.xyz, brick_lo, brick_hi);
                let chk = shell_passes_brick_dm(sh, d_brick, shell_share, need_pair_bound);
                if (chk.passed) {
                    let slot = atomicAdd(&wg_near_count, 1u);
                    wg_near[slot] = si;
                    wg_near_cand[slot] = ca;
                    wg_s_bound[slot] = chk.s_bound;
                }
            }
            workgroupBarrier();
            if (lid == 0u) {
                wg_count_uniform = atomicLoad(&wg_near_count);
            }
            let cnt_a = workgroupUniformLoad(&wg_count_uniform);

            if (cnt_a > 0u) {
                if (in_bounds) {
                    // Diagonal tile (ta, ta): reuse tile A [0..cnt_a) with no extra scan.
                    for (var ia = 0u; ia < cnt_a; ia = ia + 1u) {
                        let sa = wg_near[ia];
                        let ca = wg_near_cand[ia];
                        let s_a = wg_s_bound[ia];
                        let sha = shells[sa];
                        let cnt_a_bf = shell_nbf_from_flags(sha.info.w);
                        let da = p - sha.center_cutoff.xyz;
                        let rada = eval_radial(sha.info.x, sha.info.y, dot(da, da));
                        var nz_a = false;
                        if (rada != 0.0) {
                            let _c = eval_shell_values(sha, da.x, da.y, da.z, rada, &va_arr);
                            nz_a = true;
                        }
                        if (!nz_a && !(stats_on && lid == 0u)) {
                            continue;
                        }
                        let bfa = shell_bf_offset(sha, ca, n_cand, local_mode);

                        for (var ib = 0u; ib <= ia; ib = ib + 1u) {
                            let sb = wg_near[ib];
                            let cb = wg_near_cand[ib];
                            let is_diag = ia == ib;
                            let sym = select(2.0, 1.0, is_diag);
                            let p_ab = pair_pmax(ca, cb, sa, sb, local_mode);
                            if (!pair_passes(p_ab, sym, s_a, wg_s_bound[ib], pair_share)) {
                                continue;
                            }
                            if (stats_on && lid == 0u) {
                                local_retained_pairs = local_retained_pairs + 1u;
                            }
                            if (!nz_a) {
                                continue;
                            }

                            var term = 0.0;
                            if (is_diag) {
                                term = eval_diag_block(bfa, cnt_a_bf, &va_arr);
                            } else {
                                let shb = shells[sb];
                                let db = p - shb.center_cutoff.xyz;
                                let radb = eval_radial(shb.info.x, shb.info.y, dot(db, db));
                                if (radb == 0.0) {
                                    continue;
                                }
                                let cnt_b_bf = eval_shell_values(shb, db.x, db.y, db.z, radb, &vb_arr);
                                let bfb = shell_bf_offset(shb, cb, n_cand, local_mode);
                                term = eval_off_diag_block(bfa, cnt_a_bf, &va_arr, bfb, cnt_b_bf, &vb_arr);
                            }

                            let y = term - comp;
                            let t = rho + y;
                            comp = (t - rho) - y;
                            rho = t;
                        }
                    }
                }
                workgroupBarrier();

                // Off-diagonal tiles (ta, tb) with tb < ta: tile B uses [TILE_CAP..256).
                for (var tb = 0u; tb < ta; tb = tb + TILE_CAP) {
                    let tb_len = min(TILE_CAP, ta - tb);
                    if (lid == 0u) {
                        atomicStore(&wg_near_count, 0u);
                    }
                    workgroupBarrier();

                    for (var off = lid; off < tb_len; off = off + WG_SIZE) {
                        let cb = tb + off;
                        let si = candidates[1u + cb];
                        let sh = shells[si];
                        let d_brick = aabb_min_dist(sh.center_cutoff.xyz, brick_lo, brick_hi);
                        let chk = shell_passes_brick_dm(sh, d_brick, shell_share, need_pair_bound);
                        if (chk.passed) {
                            let slot = TILE_CAP + atomicAdd(&wg_near_count, 1u);
                            wg_near[slot] = si;
                            wg_near_cand[slot] = cb;
                            wg_s_bound[slot] = chk.s_bound;
                        }
                    }
                    workgroupBarrier();
                    if (lid == 0u) {
                        wg_count_uniform = atomicLoad(&wg_near_count);
                    }
                    let cnt_b = workgroupUniformLoad(&wg_count_uniform);

                    if (cnt_b > 0u && in_bounds) {
                        for (var ia = 0u; ia < cnt_a; ia = ia + 1u) {
                            let sa = wg_near[ia];
                            let ca = wg_near_cand[ia];
                            let s_a = wg_s_bound[ia];
                            let sha = shells[sa];
                            let cnt_a_bf = shell_nbf_from_flags(sha.info.w);
                            let da = p - sha.center_cutoff.xyz;
                            let rada = eval_radial(sha.info.x, sha.info.y, dot(da, da));
                            var nz_a = false;
                            if (rada != 0.0) {
                                let _c = eval_shell_values(sha, da.x, da.y, da.z, rada, &va_arr);
                                nz_a = true;
                            }
                            if (!nz_a && !(stats_on && lid == 0u)) {
                                continue;
                            }
                            let bfa = shell_bf_offset(sha, ca, n_cand, local_mode);

                            for (var ib = 0u; ib < cnt_b; ib = ib + 1u) {
                                let b_slot = TILE_CAP + ib;
                                let sb = wg_near[b_slot];
                                let cb = wg_near_cand[b_slot];
                                let p_ab = pair_pmax(ca, cb, sa, sb, local_mode);
                                if (!pair_passes(p_ab, 2.0, s_a, wg_s_bound[b_slot], pair_share)) {
                                    continue;
                                }
                                if (stats_on && lid == 0u) {
                                    local_retained_pairs = local_retained_pairs + 1u;
                                }
                                if (!nz_a) {
                                    continue;
                                }
                                let shb = shells[sb];
                                let db = p - shb.center_cutoff.xyz;
                                let radb = eval_radial(shb.info.x, shb.info.y, dot(db, db));
                                if (radb == 0.0) {
                                    continue;
                                }
                                let cnt_b_bf = eval_shell_values(shb, db.x, db.y, db.z, radb, &vb_arr);
                                let bfb = shell_bf_offset(shb, cb, n_cand, local_mode);
                                let term = eval_off_diag_block(bfa, cnt_a_bf, &va_arr, bfb, cnt_b_bf, &vb_arr);

                                let y = term - comp;
                                let t = rho + y;
                                comp = (t - rho) - y;
                                rho = t;
                            }
                        }
                    }
                    workgroupBarrier();
                }
            }
            workgroupBarrier();
        }
    }

    if (in_bounds) {
        let out_idx = (gid.x * ny + gid.y) * nz + gid.z;
        out_slab[out_idx] = rho;
    }

    if (stats_on && lid == 0u) {
        atomicAdd(&stats_buf[0], 1u);
        atomicAdd(&stats_buf[1], m);
        atomicAdd(&stats_buf[2], (m * (m + 1u)) / 2u);
        atomicAdd(&stats_buf[3], local_retained_pairs);
    }
}
