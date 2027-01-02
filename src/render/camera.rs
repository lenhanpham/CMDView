//! Camera projection, view matrices, and orientation helpers (backend-agnostic).

use crate::chem::{cross, dot, len, sub};

/// Camera projection mode.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Projection {
    Orthographic,
    #[allow(dead_code)]
    Perspective { fov_y_deg: f32 },
}

/// Standard orthographic / perspective viewing directions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
pub(crate) enum CameraDirection {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl CameraDirection {
    /// Return the 3x3 world-to-view rotation matrix looking from the given axis toward the origin.
    #[allow(dead_code)]
    pub(crate) fn rotation_matrix(self) -> [[f32; 3]; 3] {
        match self {
            // Default view: +Z toward viewer, +X right, +Y up
            CameraDirection::PosZ => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            // Look from -Z: -X right, +Y up, -Z toward viewer
            CameraDirection::NegZ => [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
            // Look from +X: +Z right? Use right-handed basis: right = -Z, up = +Y, fwd = +X
            CameraDirection::PosX => [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            // Look from -X: right = +Z, up = +Y, fwd = -X
            CameraDirection::NegX => [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
            // Look from +Y: right = +X, up = -Z, fwd = +Y
            CameraDirection::PosY => [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
            // Look from -Y: right = +X, up = +Z, fwd = -Y
            CameraDirection::NegY => [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
        }
    }
}

/// Complete camera description shared by CPU and GPU render backends.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Camera {
    pub(crate) rot: [[f32; 3]; 3],
    pub(crate) zoom: f32,
    pub(crate) pan: (f32, f32),
    pub(crate) size: f32,
    pub(crate) projection: Projection,
    pub(crate) viewport: (i32, i32),
    pub(crate) ratio: f32,
    pub(crate) export_override: Option<(f32, f32, f32)>,
}

impl Camera {
    /// Compute orthographic screen-space scale and pan `(k, pan_x, pan_y)`.
    #[inline]
    pub(crate) fn ortho_params(&self) -> (f32, f32, f32) {
        if let Some(ov) = self.export_override {
            ov
        } else {
            let (w, h) = (self.viewport.0 as f32, self.viewport.1 as f32);
            (
                w.min(h) / 2.0 / self.size * self.zoom,
                self.pan.0 * self.ratio,
                self.pan.1 * self.ratio,
            )
        }
    }

    /// Transform a world-space point into view-space `[vx, vy, vz]` (in Angstroms, +Z toward viewer).
    #[inline]
    pub(crate) fn to_view(&self, p: [f32; 3]) -> [f32; 3] {
        [dot(self.rot[0], p), dot(self.rot[1], p), dot(self.rot[2], p)]
    }

    /// Project a world-space point into `[sx, sy, sz]` (using active orthographic or perspective projection)
    /// together with the local effective pixels-per-Angstrom scale `k_eff`.
    #[inline]
    pub(crate) fn project_point(&self, p: [f32; 3]) -> ([f32; 3], f32) {
        let (k, pan_x, pan_y) = self.ortho_params();
        let half_w = self.viewport.0 as f32 * 0.5 + pan_x;
        let half_h = self.viewport.1 as f32 * 0.5 + pan_y;
        let v = self.to_view(p);
        let k_eff = match self.projection {
            Projection::Orthographic => k,
            Projection::Perspective { fov_y_deg } => {
                let half_fov = (fov_y_deg.clamp(5.0, 120.0) * 0.5).to_radians();
                let cam_dist = (self.size / self.zoom.max(1e-4)) / half_fov.tan().max(1e-4);
                k * (cam_dist / (cam_dist - v[2]).max(0.5))
            }
        };
        ([half_w + v[0] * k_eff, half_h - v[1] * k_eff, v[2] * k], k_eff)
    }

    /// Build a column-major 4x4 view matrix mapping world Angstroms into camera space
    /// (+X right, +Y up, -Z forward for standard right-handed clip projections).
    #[allow(dead_code)]
    pub(crate) fn view_matrix(&self) -> [[f32; 4]; 4] {
        let r = self.rot;
        let cam_dist = match self.projection {
            Projection::Orthographic => 0.0,
            Projection::Perspective { fov_y_deg } => {
                let half_fov = (fov_y_deg.clamp(5.0, 120.0) * 0.5).to_radians();
                let half_h = self.size / self.zoom.max(1e-4);
                half_h / half_fov.tan().max(1e-4)
            }
        };
        let (k, pan_x, pan_y) = self.ortho_params();
        let inv_k = if k > 1e-6 { 1.0 / k } else { 1.0 };
        let tx = pan_x * inv_k;
        let ty = -pan_y * inv_k;
        // Column-major layout matching WGSL mat4x4<f32>
        [
            [r[0][0], r[1][0], r[2][0], 0.0],
            [r[0][1], r[1][1], r[2][1], 0.0],
            [r[0][2], r[1][2], r[2][2], 0.0],
            [tx, ty, -cam_dist, 1.0],
        ]
    }

    /// Build a column-major 4x4 projection matrix with `[0, 1]` clip-space depth (for GPU rendering).
    #[allow(dead_code)]
    pub(crate) fn proj_matrix(&self, z_near: f32, z_far: f32) -> [[f32; 4]; 4] {
        let (w, h) = (self.viewport.0.max(1) as f32, self.viewport.1.max(1) as f32);
        let aspect = w / h;
        match self.projection {
            Projection::Orthographic => {
                let (k, _, _) = self.ortho_params();
                let sx = (2.0 * k) / w;
                let sy = (2.0 * k) / h;
                let depth = (z_far - z_near).max(1e-3);
                // Map view z in [-z_far, -z_near] (or centered [-half_d, +half_d]) to [0, 1]
                let sz = -1.0 / depth;
                let tz = z_far / depth;
                [
                    [sx, 0.0, 0.0, 0.0],
                    [0.0, sy, 0.0, 0.0],
                    [0.0, 0.0, sz, 0.0],
                    [0.0, 0.0, tz, 1.0],
                ]
            }
            Projection::Perspective { fov_y_deg } => {
                let f = 1.0 / (fov_y_deg.clamp(5.0, 120.0) * 0.5).to_radians().tan();
                let n = z_near.max(1e-3);
                let far = z_far.max(n + 1.0);
                let a = far / (n - far);
                let b = (far * n) / (n - far);
                [
                    [f / aspect, 0.0, 0.0, 0.0],
                    [0.0, f, 0.0, 0.0],
                    [0.0, 0.0, a, -1.0],
                    [0.0, 0.0, b, 0.0],
                ]
            }
        }
    }
}

/// Construct a right-handed 3x3 rotation matrix whose +Z view axis points along `axis`
/// (looking from `+axis` toward the origin), aligned to `up_hint`.
#[allow(dead_code)]
pub(crate) fn rotation_looking_along(axis: [f32; 3], up_hint: [f32; 3]) -> [[f32; 3]; 3] {
    let al = len(axis);
    if al < 1e-6 {
        return CameraDirection::PosZ.rotation_matrix();
    }
    let z = [axis[0] / al, axis[1] / al, axis[2] / al];
    let mut up = up_hint;
    if dot(z, up).abs() > 0.99 * len(up).max(1e-6) {
        up = if z[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    }
    let x_raw = cross(up, z);
    let xl = len(x_raw).max(1e-6);
    let x = [x_raw[0] / xl, x_raw[1] / xl, x_raw[2] / xl];
    let y = cross(z, x);
    [x, y, z]
}

/// Compute a viewing rotation looking down the bond vector `b - a`.
#[allow(dead_code)]
pub(crate) fn rotation_along_bond(a: [f32; 3], b: [f32; 3]) -> [[f32; 3]; 3] {
    rotation_looking_along(sub(b, a), [0.0, 1.0, 0.0])
}

/// Compute a viewing rotation normal to the plane spanned by three atoms `(a, b, c)`.
#[allow(dead_code)]
pub(crate) fn rotation_normal_to_plane(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [[f32; 3]; 3] {
    let n = cross(sub(b, a), sub(c, a));
    rotation_looking_along(n, sub(b, a))
}

/// Convert a 3x3 orthogonal rotation matrix to a unit quaternion `[w, x, y, z]`.
#[allow(dead_code)]
fn rot_to_quat(m: [[f32; 3]; 3]) -> [f32; 4] {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s]
    };
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-8);
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

/// Convert a unit quaternion `[w, x, y, z]` back to a 3x3 rotation matrix.
#[allow(dead_code)]
fn quat_to_rot(q: [f32; 4]) -> [[f32; 3]; 3] {
    let [w, x, y, z] = q;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

/// Spherical linear interpolation between two 3x3 rotation matrices (`t` in `[0, 1]`).
#[allow(dead_code)]
pub(crate) fn slerp_rotation(a: [[f32; 3]; 3], b: [[f32; 3]; 3], t: f32) -> [[f32; 3]; 3] {
    let t = t.clamp(0.0, 1.0);
    let qa = rot_to_quat(a);
    let mut qb = rot_to_quat(b);
    let mut cos_theta = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    if cos_theta < 0.0 {
        cos_theta = -cos_theta;
        qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
    }
    let q = if cos_theta > 0.9995 {
        let mut r = [0.0; 4];
        for i in 0..4 {
            r[i] = qa[i] + t * (qb[i] - qa[i]);
        }
        let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt().max(1e-8);
        [r[0] / n, r[1] / n, r[2] / n, r[3] / n]
    } else {
        let theta = cos_theta.clamp(-1.0, 1.0).acos();
        let sin_theta = theta.sin().max(1e-6);
        let wa = ((1.0 - t) * theta).sin() / sin_theta;
        let wb = (t * theta).sin() / sin_theta;
        [
            wa * qa[0] + wb * qb[0],
            wa * qa[1] + wb * qb[1],
            wa * qa[2] + wb * qb[2],
            wa * qa[3] + wb * qb[3],
        ]
    };
    quat_to_rot(q)
}
