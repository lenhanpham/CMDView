// Screened GPU compute shader for molecular orbital evaluation on a 3D Bohr grid slab.
// Evaluates contracted Gaussian shells s, p, d (5/6), f (7/10), and g (9/15) matching `chem/basis.rs`.

struct GridUniform {
    // [ox, oy, oz, slab_i0]
    origin_slab: vec4<f32>,
    ax0: vec4<f32>,
    ax1: vec4<f32>,
    ax2: vec4<f32>,
    // [slab_nx, ny, nz, n_shells]
    dims: vec4<u32>,
    // [nbf, 0, 0, 0]
    info: vec4<u32>,
};

struct GpuShell {
    // [cx, cy, cz, cutoff_r2]
    center_cutoff: vec4<f32>,
    // [prim_start, prim_count, bf_start, packed_flags]
    // packed_flags: bits 0..2 = l (0..4), bit 3 = pure, bits 4..5 = conv (0=Fchk, 1=MoldenStd, 2=MoldenFlipFg)
    info: vec4<u32>,
};

struct GpuPrim {
    alpha: f32,
    coef: f32,
};

@group(0) @binding(0) var<uniform> u_grid: GridUniform;
@group(0) @binding(1) var<storage, read> shells: array<GpuShell>;
@group(0) @binding(2) var<storage, read> prims: array<GpuPrim>;
@group(0) @binding(3) var<storage, read> mo_coefs: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_slab: array<f32>;

fn eval_shell_radial(prim_start: u32, prim_count: u32, r2: f32) -> f32 {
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

fn eval_shell_dot_mo(sh: GpuShell, dx: f32, dy: f32, dz: f32, rad: f32) -> f32 {
    let off = sh.info.z;
    let flags = sh.info.w;
    let l = flags & 7u;
    let pure = ((flags >> 3u) & 1u) != 0u;
    let conv = (flags >> 4u) & 3u;

    if (l == 0u) {
        return mo_coefs[off] * rad;
    }
    if (l == 1u) {
        return (mo_coefs[off] * dx + mo_coefs[off + 1u] * dy + mo_coefs[off + 2u] * dz) * rad;
    }

    let xx = dx * dx;
    let yy = dy * dy;
    let zz = dz * dz;

    if (l == 2u) {
        let s3 = 1.7320508;
        if (pure) {
            let v0 = zz - 0.5 * (xx + yy);
            let v1 = s3 * dx * dz;
            let v2 = s3 * dy * dz;
            let v3 = 0.5 * s3 * (xx - yy);
            let v4 = s3 * dx * dy;
            return (mo_coefs[off] * v0 + mo_coefs[off + 1u] * v1 + mo_coefs[off + 2u] * v2
                + mo_coefs[off + 3u] * v3 + mo_coefs[off + 4u] * v4) * rad;
        } else {
            return (mo_coefs[off] * xx + mo_coefs[off + 1u] * yy + mo_coefs[off + 2u] * zz
                + mo_coefs[off + 3u] * (s3 * dx * dy) + mo_coefs[off + 4u] * (s3 * dx * dz)
                + mo_coefs[off + 5u] * (s3 * dy * dz)) * rad;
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
            var acc = 0.0;
            acc = acc + mo_coefs[off + 0u] * (dz * (zz - 1.5 * rxy2));
            acc = acc + mo_coefs[off + 1u] * (s6_4 * dx * (4.0 * zz - rxy2));
            acc = acc + mo_coefs[off + 2u] * (s6_4 * dy * (4.0 * zz - rxy2));
            acc = acc + mo_coefs[off + 3u] * (s15_2 * dz * (xx - yy));
            acc = acc + mo_coefs[off + 4u] * (s15 * dx * dy * dz);
            acc = acc + mo_coefs[off + 5u] * (s10_4 * dx * (xx - 3.0 * yy));
            acc = acc + mo_coefs[off + 6u] * (s10_4 * dy * (3.0 * xx - yy));
            return acc * rad;
        } else {
            let s5 = 2.236068;
            let s15 = 3.8729833;
            var acc = 0.0;
            acc = acc + mo_coefs[off + 0u] * (dx * xx);
            acc = acc + mo_coefs[off + 1u] * (dy * yy);
            acc = acc + mo_coefs[off + 2u] * (dz * zz);
            acc = acc + mo_coefs[off + 3u] * (s5 * dx * yy);
            acc = acc + mo_coefs[off + 4u] * (s5 * xx * dy);
            acc = acc + mo_coefs[off + 5u] * (s5 * xx * dz);
            acc = acc + mo_coefs[off + 6u] * (s5 * dx * zz);
            acc = acc + mo_coefs[off + 7u] * (s5 * dy * zz);
            acc = acc + mo_coefs[off + 8u] * (s5 * yy * dz);
            acc = acc + mo_coefs[off + 9u] * (s15 * dx * dy * dz);
            return acc * rad;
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
            var acc = 0.0;
            acc = acc + mo_coefs[off + 0u] * (z4 - 3.0 * zz * rxy2 + 0.375 * (x4 + 2.0 * xx * yy + y4));
            acc = acc + mo_coefs[off + 1u] * (s10_4 * dx * dz * (4.0 * zz - 3.0 * rxy2));
            acc = acc + mo_coefs[off + 2u] * (s10_4 * dy * dz * (4.0 * zz - 3.0 * rxy2));
            acc = acc + mo_coefs[off + 3u] * (s5_4 * (xx - yy) * (6.0 * zz - rxy2));
            acc = acc + mo_coefs[off + 4u] * (s5_2 * dx * dy * (6.0 * zz - rxy2));
            acc = acc + mo_coefs[off + 5u] * (s70_4 * dx * dz * (xx - 3.0 * yy));
            acc = acc + mo_coefs[off + 6u] * (s70_4 * dy * dz * (3.0 * xx - yy));
            acc = acc + mo_coefs[off + 7u] * (s35_8 * (x4 - 6.0 * xx * yy + y4));
            acc = acc + mo_coefs[off + 8u] * (s35_2 * dx * dy * (xx - yy));
            return acc * rad;
        } else {
            let s7 = 2.6457513;
            let s35_3 = 3.4156503;
            let s35 = 5.9160798;
            var acc = 0.0;
            if (conv == 0u) {
                // Fchk ordering: z4, yz3, y2z2, y3z, y4, xz3, xyz2, xy2z, xy3, x2z2, x2yz, x2y2, x3z, x3y, x4
                acc = acc + mo_coefs[off +  0u] * z4;
                acc = acc + mo_coefs[off +  1u] * (s7 * dy * z3);
                acc = acc + mo_coefs[off +  2u] * (s35_3 * yy * zz);
                acc = acc + mo_coefs[off +  3u] * (s7 * y3 * dz);
                acc = acc + mo_coefs[off +  4u] * y4;
                acc = acc + mo_coefs[off +  5u] * (s7 * dx * z3);
                acc = acc + mo_coefs[off +  6u] * (s35 * dx * dy * zz);
                acc = acc + mo_coefs[off +  7u] * (s35 * dx * yy * dz);
                acc = acc + mo_coefs[off +  8u] * (s7 * dx * y3);
                acc = acc + mo_coefs[off +  9u] * (s35_3 * xx * zz);
                acc = acc + mo_coefs[off + 10u] * (s35 * xx * dy * dz);
                acc = acc + mo_coefs[off + 11u] * (s35_3 * xx * yy);
                acc = acc + mo_coefs[off + 12u] * (s7 * x3 * dz);
                acc = acc + mo_coefs[off + 13u] * (s7 * x3 * dy);
                acc = acc + mo_coefs[off + 14u] * x4;
            } else {
                // Molden ordering: x4, y4, z4, x3y, x3z, xy3, y3z, xz3, yz3, x2y2, x2z2, y2z2, x2yz, xy2z, xyz2
                acc = acc + mo_coefs[off +  0u] * x4;
                acc = acc + mo_coefs[off +  1u] * y4;
                acc = acc + mo_coefs[off +  2u] * z4;
                acc = acc + mo_coefs[off +  3u] * (s7 * x3 * dy);
                acc = acc + mo_coefs[off +  4u] * (s7 * x3 * dz);
                acc = acc + mo_coefs[off +  5u] * (s7 * dx * y3);
                acc = acc + mo_coefs[off +  6u] * (s7 * y3 * dz);
                acc = acc + mo_coefs[off +  7u] * (s7 * dx * z3);
                acc = acc + mo_coefs[off +  8u] * (s7 * dy * z3);
                acc = acc + mo_coefs[off +  9u] * (s35_3 * xx * yy);
                acc = acc + mo_coefs[off + 10u] * (s35_3 * xx * zz);
                acc = acc + mo_coefs[off + 11u] * (s35_3 * yy * zz);
                acc = acc + mo_coefs[off + 12u] * (s35 * xx * dy * dz);
                acc = acc + mo_coefs[off + 13u] * (s35 * dx * yy * dz);
                acc = acc + mo_coefs[off + 14u] * (s35 * dx * dy * zz);
            }
            return acc * rad;
        }
    }

    return 0.0;
}

@compute @workgroup_size(4, 4, 4)
fn cs_orbital(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    var psi = 0.0;
    var comp = 0.0; // Kahan compensation
    for (var si = 0u; si < n_shells; si = si + 1u) {
        let sh = shells[si];
        let d = p - sh.center_cutoff.xyz;
        let r2 = dot(d, d);
        if (r2 > sh.center_cutoff.w) {
            continue;
        }
        let rad = eval_shell_radial(sh.info.x, sh.info.y, r2);
        if (rad == 0.0) {
            continue;
        }
        let term = eval_shell_dot_mo(sh, d.x, d.y, d.z, rad);
        let y = term - comp;
        let t = psi + y;
        comp = (t - psi) - y;
        psi = t;
    }

    let out_idx = (gid.x * ny + gid.y) * nz + gid.z;
    out_slab[out_idx] = psi;
}
