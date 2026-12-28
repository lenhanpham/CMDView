// Screened GPU compute shader for electron / spin / post-SCF density evaluation on a 3D Bohr grid slab.
// Supports two entry points:
// - `cs_density_orbitals`: rho(r) = sum_occ w_k * psi_k(r)^2 (fast O(N_occ * N_near))
// - `cs_density_matrix`:   rho(r) = phi(r)^T P phi(r) from packed lower-triangular density matrix P (Kahan sum).

struct GridUniform {
    origin_slab: vec4<f32>,
    ax0: vec4<f32>,
    ax1: vec4<f32>,
    ax2: vec4<f32>,
    // [slab_nx, ny, nz, n_shells]
    dims: vec4<u32>,
    // [nbf, n_occ_or_0, 0, 0]
    info: vec4<u32>,
};

struct GpuShell {
    center_cutoff: vec4<f32>,
    info: vec4<u32>,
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
// For `cs_density_orbitals`: `[n_occ]` occupation weights; unused (1 dummy f32) for `cs_density_matrix`.
@group(0) @binding(4) var<storage, read> data_b: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_slab: array<f32>;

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

@compute @workgroup_size(4, 4, 4)
fn cs_density_orbitals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slab_nx = u_grid.dims.x;
    let ny = u_grid.dims.y;
    let nz = u_grid.dims.z;
    if (gid.x >= slab_nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let fi = u_grid.origin_slab.w + f32(gid.x);
    let fj = f32(gid.y);
    let fk = f32(gid.z);
    let p = u_grid.origin_slab.xyz + u_grid.ax0.xyz * fi + u_grid.ax1.xyz * fj + u_grid.ax2.xyz * fk;

    let n_shells = u_grid.dims.w;
    let nbf = u_grid.info.x;
    let n_occ = u_grid.info.y;

    var rho = 0.0;
    var comp = 0.0;
    var sh_vals: array<f32, 15>;

    for (var oi = 0u; oi < n_occ; oi = oi + 1u) {
        let mo_base = oi * nbf;
        var psi = 0.0;
        for (var si = 0u; si < n_shells; si = si + 1u) {
            let sh = shells[si];
            let d = p - sh.center_cutoff.xyz;
            let r2 = dot(d, d);
            if (r2 > sh.center_cutoff.w) {
                continue;
            }
            let rad = eval_radial(sh.info.x, sh.info.y, r2);
            if (rad == 0.0) {
                continue;
            }
            let cnt = eval_shell_values(sh, d.x, d.y, d.z, rad, &sh_vals);
            let bf0 = sh.info.z;
            for (var m = 0u; m < cnt; m = m + 1u) {
                psi = psi + data_a[mo_base + bf0 + m] * sh_vals[m];
            }
        }
        let term = data_b[oi] * psi * psi;
        let y = term - comp;
        let t = rho + y;
        comp = (t - rho) - y;
        rho = t;
    }

    out_slab[(gid.x * ny + gid.y) * nz + gid.z] = rho;
}

@compute @workgroup_size(4, 4, 4)
fn cs_density_matrix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slab_nx = u_grid.dims.x;
    let ny = u_grid.dims.y;
    let nz = u_grid.dims.z;
    if (gid.x >= slab_nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let fi = u_grid.origin_slab.w + f32(gid.x);
    let fj = f32(gid.y);
    let fk = f32(gid.z);
    let p = u_grid.origin_slab.xyz + u_grid.ax0.xyz * fi + u_grid.ax1.xyz * fj + u_grid.ax2.xyz * fk;

    let n_shells = u_grid.dims.w;
    var rho = 0.0;
    var comp = 0.0;
    var va_arr: array<f32, 15>;
    var vb_arr: array<f32, 15>;

    // Screened shell-pair quadratic form: sum_{sa >= sb} phi_sa^T P_{sa,sb} phi_sb
    for (var sa = 0u; sa < n_shells; sa = sa + 1u) {
        let sha = shells[sa];
        let da = p - sha.center_cutoff.xyz;
        let r2a = dot(da, da);
        if (r2a > sha.center_cutoff.w) {
            continue;
        }
        let rada = eval_radial(sha.info.x, sha.info.y, r2a);
        if (rada == 0.0) {
            continue;
        }
        let cnt_a = eval_shell_values(sha, da.x, da.y, da.z, rada, &va_arr);
        let bfa = sha.info.z;

        // Diagonal shell block (sa == sb)
        var block = 0.0;
        for (var i = 0u; i < cnt_a; i = i + 1u) {
            let ia = bfa + i;
            let row = (ia * (ia + 1u)) / 2u;
            let vi = va_arr[i];
            var inner = 0.0;
            for (var j = 0u; j < i; j = j + 1u) {
                inner = inner + data_a[row + bfa + j] * va_arr[j];
            }
            block = block + vi * (data_a[row + ia] * vi + 2.0 * inner);
        }

        // Off-diagonal shell pairs (sb < sa, multiplied by 2 by symmetry)
        for (var sb = 0u; sb < sa; sb = sb + 1u) {
            let shb = shells[sb];
            let db = p - shb.center_cutoff.xyz;
            let r2b = dot(db, db);
            if (r2b > shb.center_cutoff.w) {
                continue;
            }
            let radb = eval_radial(shb.info.x, shb.info.y, r2b);
            if (radb == 0.0) {
                continue;
            }
            let cnt_b = eval_shell_values(shb, db.x, db.y, db.z, radb, &vb_arr);
            let bfb = shb.info.z;
            var pair_sum = 0.0;
            for (var i = 0u; i < cnt_a; i = i + 1u) {
                let ia = bfa + i;
                let row = (ia * (ia + 1u)) / 2u;
                var inner = 0.0;
                for (var j = 0u; j < cnt_b; j = j + 1u) {
                    inner = inner + data_a[row + bfb + j] * vb_arr[j];
                }
                pair_sum = pair_sum + va_arr[i] * inner;
            }
            block = block + 2.0 * pair_sum;
        }

        let y = block - comp;
        let t = rho + y;
        comp = (t - rho) - y;
        rho = t;
    }

    out_slab[(gid.x * ny + gid.y) * nz + gid.z] = rho;
}
