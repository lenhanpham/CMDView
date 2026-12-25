//! Camera orientation presets, principal-axes "Best View", saved view slots, and smooth slerp transitions.

use super::App;
use crate::io::formats;
use crate::render::camera::{
    rotation_along_bond, rotation_looking_along, rotation_normal_to_plane, slerp_rotation,
    CameraDirection, Projection,
};
use std::time::{Duration, Instant};

/// Saved camera state stored in slots `1..=9`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SavedCameraView {
    pub(crate) rot: [[f32; 3]; 3],
    pub(crate) zoom: f32,
    pub(crate) pan: (f32, f32),
    pub(crate) projection: Projection,
}

/// Active smooth quaternion rotation transition (~250 ms).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraTransition {
    start_rot: [[f32; 3]; 3],
    target_rot: [[f32; 3]; 3],
    start: Instant,
    duration: Duration,
}

impl App {
    /// Start a smooth 250 ms slerp rotation toward `target_rot`.
    pub(crate) fn start_camera_transition(&mut self, target_rot: [[f32; 3]; 3]) {
        self.view.cam_transition = Some(CameraTransition {
            start_rot: self.view.rot,
            target_rot,
            start: Instant::now(),
            duration: Duration::from_millis(250),
        });
        self.reset_gpu_refinement();
    }

    /// Advance any active camera slerp transition. Returns `(changed, next_wake)`.
    pub(crate) fn tick_camera_transition(&mut self, now: Instant) -> (bool, Option<Instant>) {
        let Some(tr) = self.view.cam_transition else {
            return (false, None);
        };
        let elapsed = now.saturating_duration_since(tr.start);
        let raw_t = (elapsed.as_secs_f32() / tr.duration.as_secs_f32()).clamp(0.0, 1.0);
        // Smoothstep ease-in-out
        let t = raw_t * raw_t * (3.0 - 2.0 * raw_t);
        self.view.rot = slerp_rotation(tr.start_rot, tr.target_rot, t);
        self.reset_gpu_refinement();
        if raw_t >= 1.0 {
            self.view.rot = tr.target_rot;
            self.view.cam_transition = None;
            (true, None)
        } else {
            (true, Some(now + Duration::from_millis(16)))
        }
    }

    pub(crate) fn view_along_direction(&mut self, dir: CameraDirection) {
        self.start_camera_transition(dir.rotation_matrix());
        self.message = format!(
            "Camera: {}",
            match dir {
                CameraDirection::PosX => "+X",
                CameraDirection::NegX => "-X",
                CameraDirection::PosY => "+Y",
                CameraDirection::NegY => "-Y",
                CameraDirection::PosZ => "+Z",
                CameraDirection::NegZ => "-Z",
            }
        );
    }

    /// Orient camera looking along unit-cell lattice vector `a` (0), `b` (1), or `c` (2).
    pub(crate) fn view_along_cell_axis(&mut self, axis_idx: usize) -> bool {
        let Some(vecs) = self.mol.cell.and_then(formats::cell_vectors) else {
            return false;
        };
        let Some(&axis) = vecs.get(axis_idx) else {
            return false;
        };
        let up = vecs[(axis_idx + 1) % 3];
        self.start_camera_transition(rotation_looking_along(axis, up));
        let lbl = ["a", "b", "c"][axis_idx];
        self.message = format!("Camera: along lattice vector {lbl}");
        true
    }

    /// Orient camera looking down the bond between the first two picked atoms.
    pub(crate) fn view_along_picked_bond(&mut self) -> bool {
        if self.input.pick.len() < 2 {
            return false;
        }
        let (a, b) = (self.input.pick[0], self.input.pick[1]);
        if a >= self.mol.atoms.len() || b >= self.mol.atoms.len() {
            return false;
        }
        let rot = rotation_along_bond(self.mol.atoms[a].p, self.mol.atoms[b].p);
        self.start_camera_transition(rot);
        self.message = format!(
            "Camera: along {}{}–{}{}",
            self.mol.atoms[a].s,
            a + 1,
            self.mol.atoms[b].s,
            b + 1
        );
        true
    }

    /// Orient camera perpendicular to the plane spanned by the first three picked atoms.
    pub(crate) fn view_normal_to_picked_plane(&mut self) -> bool {
        if self.input.pick.len() < 3 {
            return false;
        }
        let (a, b, c) = (self.input.pick[0], self.input.pick[1], self.input.pick[2]);
        if a >= self.mol.atoms.len() || b >= self.mol.atoms.len() || c >= self.mol.atoms.len() {
            return false;
        }
        let rot = rotation_normal_to_plane(
            self.mol.atoms[a].p,
            self.mol.atoms[b].p,
            self.mol.atoms[c].p,
        );
        self.start_camera_transition(rot);
        self.message = format!("Camera: normal to atoms {}, {}, {}", a + 1, b + 1, c + 1);
        true
    }

    /// Orient camera along principal axes of the visible atom cloud (broadest face toward viewer).
    pub(crate) fn view_best_principal_axes(&mut self) -> bool {
        let pts: Vec<[f32; 3]> = (0..self.mol.atoms.len())
            .filter(|&i| self.visible(i))
            .map(|i| self.mol.atoms[i].p)
            .collect();
        if pts.len() < 2 {
            self.start_camera_transition(CameraDirection::PosZ.rotation_matrix());
            return false;
        }
        let rot = best_view_rotation(&pts);
        self.start_camera_transition(rot);
        self.message = "Camera: best view (principal axes)".into();
        true
    }

    pub(crate) fn toggle_projection(&mut self) {
        self.view.projection = match self.view.projection {
            Projection::Orthographic => Projection::Perspective {
                fov_y_deg: self.view.persp_fov_deg,
            },
            Projection::Perspective { .. } => Projection::Orthographic,
        };
        self.reset_gpu_refinement();
        self.message = match self.view.projection {
            Projection::Orthographic => "Camera: Orthographic".into(),
            Projection::Perspective { fov_y_deg } => {
                format!("Camera: Perspective ({fov_y_deg:.0}° FOV)")
            }
        };
    }

    pub(crate) fn save_camera_slot(&mut self, slot: usize) {
        if slot >= 9 {
            return;
        }
        self.view.saved_views[slot] = Some(SavedCameraView {
            rot: self.view.rot,
            zoom: self.view.zoom,
            pan: self.view.pan,
            projection: self.view.projection,
        });
        self.message = format!("Saved camera view {}", slot + 1);
    }

    pub(crate) fn recall_camera_slot(&mut self, slot: usize) -> bool {
        let Some(Some(sv)) = self.view.saved_views.get(slot).copied() else {
            return false;
        };
        self.view.zoom = sv.zoom;
        self.view.pan = sv.pan;
        self.view.projection = sv.projection;
        if let Projection::Perspective { fov_y_deg } = sv.projection {
            self.view.persp_fov_deg = fov_y_deg;
        }
        self.start_camera_transition(sv.rot);
        self.message = format!("Recalled camera view {}", slot + 1);
        true
    }

    pub(crate) fn reset_gpu_refinement(&mut self) {
        self.view.refine_samples_done = 0;
        self.view.refine_step_pending = false;
        self.view.refine_due = None;
    }
}

/// Compute a right-handed 3x3 rotation placing the largest principal variance along +X,
/// second along +Y, and smallest along +Z (facing the viewer broadside).
pub(crate) fn best_view_rotation(pts: &[[f32; 3]]) -> [[f32; 3]; 3] {
    if pts.len() < 2 {
        return CameraDirection::PosZ.rotation_matrix();
    }
    let n = pts.len() as f64;
    let mut mean = [0.0f64; 3];
    for p in pts {
        for k in 0..3 {
            mean[k] += p[k] as f64 / n;
        }
    }
    let mut cov = [[0.0f64; 3]; 3];
    for p in pts {
        let d = [p[0] as f64 - mean[0], p[1] as f64 - mean[1], p[2] as f64 - mean[2]];
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
    }

    // Symmetric 3x3 Jacobi eigendecomposition (converges to machine precision in <= 24 sweeps)
    let mut a = cov;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        for &(i, j) in &[(0, 2), (1, 2)] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }

    // Sort eigenvectors descending by eigenvalue (col 0 = largest -> X, col 1 -> Y, col 2 = smallest -> Z)
    let mut cols = [
        (a[0][0], [v[0][0] as f32, v[1][0] as f32, v[2][0] as f32]),
        (a[1][1], [v[0][1] as f32, v[1][1] as f32, v[2][1] as f32]),
        (a[2][2], [v[0][2] as f32, v[1][2] as f32, v[2][2] as f32]),
    ];
    cols.sort_by(|x, y| y.0.total_cmp(&x.0));

    let x = cols[0].1;
    let y = cols[1].1;
    // Enforce right-handed determinant = +1
    let mut z = [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ];
    let zl = (z[0] * z[0] + z[1] * z[1] + z[2] * z[2]).sqrt().max(1e-6);
    z = [z[0] / zl, z[1] / zl, z[2] / zl];
    [x, y, z]
}
