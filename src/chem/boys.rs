//! Tabulated 6-term Taylor + downward-recurrence Boys function `F_m(T)` (`0 <= m <= 12`).

use std::f64::consts::PI;
use std::sync::OnceLock;

pub(crate) const BOYS_DT: f64 = 0.05;
pub(crate) const BOYS_T_MAX: f64 = 45.0;
pub(crate) const BOYS_TAYLOR_TERMS: usize = 6;
pub(crate) const BOYS_M_MAX: usize = 12;
pub(crate) const BOYS_TABLE_M: usize = BOYS_M_MAX + BOYS_TAYLOR_TERMS;
pub(crate) const BOYS_TABLE_NT: usize = 901;

static BOYS_TABLE: OnceLock<Box<[f64]>> = OnceLock::new();

/// Positive-term power series + downward recurrence reference for `0 <= T <= BOYS_T_MAX`.
/// Every term in both the series and downward recurrence is non-negative, avoiding the
/// `1.0 - erfc(sqrt(T))` cancellation loss of upward recursion for `T > 18`.
pub(crate) fn boys_series_exact(m_max: usize, t: f64, out: &mut [f64]) {
    debug_assert!(out.len() > m_max);
    if t <= 0.0 {
        for (m, slot) in out.iter_mut().enumerate().take(m_max + 1) {
            *slot = 1.0 / (2 * m + 1) as f64;
        }
        return;
    }
    let exp_mt = (-t).exp();
    let two_t = 2.0 * t;
    let mut term = 1.0 / (2 * m_max + 1) as f64;
    let mut sum = term;
    for k in 1..256 {
        term *= two_t / (2 * (m_max + k) + 1) as f64;
        sum += term;
        if term <= 1e-17 * sum {
            break;
        }
    }
    out[m_max] = exp_mt * sum;
    for m in (1..=m_max).rev() {
        out[m - 1] = (two_t * out[m] + exp_mt) / (2 * m - 1) as f64;
    }
}

/// Return the lazily initialized row-major `[BOYS_TABLE_NT * BOYS_TABLE_M]` Boys table.
pub(crate) fn boys_table() -> &'static [f64] {
    BOYS_TABLE.get_or_init(|| {
        let mut tab = vec![0.0_f64; BOYS_TABLE_NT * BOYS_TABLE_M];
        for k in 0..BOYS_TABLE_NT {
            let tk = (k as f64) * BOYS_DT;
            let row = &mut tab[k * BOYS_TABLE_M..(k + 1) * BOYS_TABLE_M];
            boys_series_exact(BOYS_TABLE_M - 1, tk, row);
        }
        tab.into_boxed_slice()
    })
}

/// Evaluate `F_0(t) ..= F_{m_max}(t)` (`m_max <= BOYS_M_MAX`) using the 6-term Taylor table
/// for `t < BOYS_T_MAX` and upward asymptotic recurrence for `t >= BOYS_T_MAX`.
const INV_FACT_6: [f64; BOYS_TAYLOR_TERMS] = [
    1.0,
    1.0,
    0.5,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
];

const INV_ODD_13: [f64; BOYS_M_MAX + 1] = [
    1.0,
    1.0 / 3.0,
    0.2,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0,
    1.0 / 25.0,
];

/// Fast `F_0(t)` evaluation from the 6-term Taylor table (`t < BOYS_T_MAX`) or asymptotic formula.
#[inline]
pub(crate) fn boys_f0_table(t: f64) -> f64 {
    let tc = t.max(0.0);
    if tc >= BOYS_T_MAX {
        return 0.5 * (PI / tc).sqrt();
    }
    let tab = boys_table();
    let k = ((tc / BOYS_DT).round() as usize).min(BOYS_TABLE_NT - 1);
    let tk = (k as f64) * BOYS_DT;
    let delta = tk - tc;
    let base = k * BOYS_TABLE_M;
    let mut f = tab[base + 5] * INV_FACT_6[5];
    f = f * delta + tab[base + 4] * INV_FACT_6[4];
    f = f * delta + tab[base + 3] * INV_FACT_6[3];
    f = f * delta + tab[base + 2] * INV_FACT_6[2];
    f = f * delta + tab[base + 1];
    f * delta + tab[base]
}

/// Evaluate `F_0(t) ..= F_{m_max}(t)` (`m_max <= BOYS_M_MAX`) using the 6-term Taylor table
/// for `t < BOYS_T_MAX` and upward asymptotic recurrence for `t >= BOYS_T_MAX`.
pub(crate) fn boys_vec_table(m_max: usize, t: f64, out: &mut [f64]) {
    debug_assert!(m_max <= BOYS_M_MAX);
    debug_assert!(out.len() > m_max);
    let tc = t.max(0.0);
    if tc >= BOYS_T_MAX {
        out[0] = 0.5 * (PI / tc).sqrt();
        let inv2t = 0.5 / tc;
        for m in 0..m_max {
            out[m + 1] = (2 * m + 1) as f64 * out[m] * inv2t;
        }
        return;
    }
    let tab = boys_table();
    let k = ((tc / BOYS_DT).round() as usize).min(BOYS_TABLE_NT - 1);
    let tk = (k as f64) * BOYS_DT;
    let delta = tk - tc;
    let base = k * BOYS_TABLE_M + m_max;
    let mut fm = tab[base + 5] * INV_FACT_6[5];
    fm = fm * delta + tab[base + 4] * INV_FACT_6[4];
    fm = fm * delta + tab[base + 3] * INV_FACT_6[3];
    fm = fm * delta + tab[base + 2] * INV_FACT_6[2];
    fm = fm * delta + tab[base + 1];
    fm = fm * delta + tab[base];
    out[m_max] = fm;
    if m_max > 0 {
        let exp_mt = (-tc).exp();
        let two_t = 2.0 * tc;
        for m in (1..=m_max).rev() {
            out[m - 1] = (two_t * out[m] + exp_mt) * INV_ODD_13[m - 1];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boys_table_matches_series_dense_sweep() {
        let mut sample_ts: Vec<f64> = Vec::with_capacity(4600);
        let mut t = 0.0_f64;
        while t <= 60.0 {
            sample_ts.push(t);
            t += 0.0137;
        }
        // Review-Focus edge values: t = 0, 1e-12, k*dt +- eps, 44.999, 45, 1e4.
        sample_ts.extend([0.0, 1e-12, 1e-8, 44.999, 45.0, 60.0, 1e4]);
        for k in [0usize, 1, 2, 17, 360, 839, 840, 899, 900] {
            let tk = k as f64 * BOYS_DT;
            for eps in [-1e-9, -1e-5, 0.0, 1e-5, 1e-9, 0.025 - 1e-9, 0.025] {
                let cand = (tk + eps).max(0.0);
                sample_ts.push(cand);
            }
        }

        let mut tab_out = [0.0_f64; BOYS_M_MAX + 1];
        let mut ref_out = [0.0_f64; BOYS_M_MAX + 1];
        let mut legacy_out = [0.0_f64; BOYS_M_MAX + 1];

        for m_max in 0..=BOYS_M_MAX {
            for &tv in &sample_ts {
                boys_vec_table(m_max, tv, &mut tab_out[..=m_max]);
                if tv < BOYS_T_MAX {
                    boys_series_exact(m_max, tv, &mut ref_out[..=m_max]);
                    for m in 0..=m_max {
                        let diff = (tab_out[m] - ref_out[m]).abs();
                        let tol = 1e-12 * ref_out[m].max(1e-30);
                        assert!(
                            diff <= tol,
                            "table vs positive series mismatch at m_max={m_max} m={m} t={tv}: got={:.16e} exp={:.16e} diff={diff:.3e} tol={tol:.3e}",
                            tab_out[m],
                            ref_out[m]
                        );
                    }
                }
                crate::chem::esp::boys_vec(m_max, tv, &mut legacy_out[..=m_max]);
                for m in 0..=m_max {
                    let diff = (tab_out[m] - legacy_out[m]).abs();
                    let tol = if tv >= BOYS_T_MAX || tv < 36.0 {
                        1e-12 * legacy_out[m].max(1e-30)
                    } else {
                        1e-12
                    };
                    assert!(
                        diff <= tol,
                        "table vs esp::boys_vec mismatch at m_max={m_max} m={m} t={tv}: got={:.16e} legacy={:.16e} diff={diff:.3e} tol={tol:.3e}",
                        tab_out[m],
                        legacy_out[m]
                    );
                }
            }
        }
    }

    #[test]
    fn boys_table_downward_recursion_stable_small_t() {
        let mut out = [0.0_f64; BOYS_M_MAX + 1];
        boys_vec_table(BOYS_M_MAX, 0.0, &mut out);
        for (m, &v) in out.iter().enumerate() {
            let exp = 1.0 / (2 * m + 1) as f64;
            assert!(
                (v - exp).abs() <= 1e-14,
                "F_{m}(0) mismatch: got={v:.16e} exp={exp:.16e}"
            );
        }
        for &tv in &[1e-12_f64, 1e-6] {
            let mut ref_out = [0.0_f64; BOYS_M_MAX + 1];
            boys_vec_table(BOYS_M_MAX, tv, &mut out);
            boys_series_exact(BOYS_M_MAX, tv, &mut ref_out);
            for m in 0..=BOYS_M_MAX {
                assert!(
                    (out[m] - ref_out[m]).abs() <= 1e-14,
                    "small-t F_{m}({tv}) mismatch: got={:.16e} exp={:.16e}",
                    out[m],
                    ref_out[m]
                );
            }
        }
    }
}
