/*
 * _anatomy.c - Zoe's Physical Vocal Anatomy Engine v2
 *
 * Pure C99 physical simulation (zero external libraries beyond libm),
 * incorporating reverse-engineered acoustic physics from VocalTractLab,
 * Pink Trombone, and Klatt80/KlattSyn:
 *   1. Lungs & Diaphragm + Subglottal Trachea Waveguide (Lulich et al. / VTL):
 *      finite air reservoir draining with real glottal airflow, physical
 *      inhales, and a passive subglottal trachea tube below the folds.
 *   2. Larynx (Two-Mass Vocal Fold Model + Klatt 1990 F0 Flutter):
 *      coupled lower/upper fold masses driven by Bernoulli intraglottal
 *      pressure, midline collision, phonation threshold pressure, aspiration
 *      turbulence, triple-incommensurate physiological flutter (4.7/7.1/12.7 Hz),
 *      plus biological animal extensions (cat purr, avian syrinx, dolphin
 *      whistle, whale/elephant false vocal folds).
 *   3. Vocal Tract (44-segment power-normalized Kelly-Lochbaum Waveguide):
 *      - Passive 3-way Householder junction at lower pharynx (seg 5) into
 *        paired Piriform Fossae (VTL / Dang & Honda: natural 3.8-4.8 kHz zero).
 *      - Passive 3-way Householder velopharyngeal junction (seg 17) into an
 *        MRI-measured Nasal Tract (Dang & Honda 1994 area function).
 *      - Automatic Reynolds/Pink-Trombone constriction turbulence + explicit
 *        consonant frication & intra-oral plosive pressure buildup/release.
 *
 * Compiled with: gcc -O3 -march=native -shared -fPIC _anatomy.c -lm -o libzoe_anatomy.so
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define N_TRACT 44
#define PIRIFORM_START 5
#define NOSE_START 17
#define MAX_NOSE 48
#define MAX_PIRIFORM 12
#define MAX_TRACHEA 64
#define SOUND_SPEED_CM_S 35300.0
#define PI 3.14159265358979323846

/* Dang & Honda (1994) Subject 1 MRI-measured human nasal cavity cross-sectional area (cm^2) */
static const double DANG_HONDA_NOSE_AREA[19] = {
    1.63, 2.07, 2.72, 3.59, 4.24, 3.26, 3.04, 3.04, 2.72, 2.50,
    2.39, 2.39, 1.85, 0.76, 1.41, 1.74, 1.30, 1.74, 0.76
};

/* Fast deterministic xorshift64* PRNG for aspiration / fricative turbulence */
typedef struct {
    uint64_t s;
} Rng;

static inline double rng_uniform(Rng *r) {
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double rng_white(Rng *r) {
    return (rng_uniform(r) + rng_uniform(r) + rng_uniform(r) - 1.5) * 2.0;
}

static inline double clampd(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* Simple 2-pole biquad filter state for anti-aliasing / turbulence shaping */
typedef struct {
    double b0, b1, b2, a1, a2;
    double z1, z2;
} Biquad;

static void biquad_reset(Biquad *q) {
    q->z1 = q->z2 = 0.0;
}

static void biquad_lowpass(Biquad *q, double fc, double sr, double Q) {
    double w0 = 2.0 * PI * clampd(fc, 20.0, 0.45 * sr) / sr;
    double cw = cos(w0), sw = sin(w0);
    double alpha = sw / (2.0 * Q);
    double a0 = 1.0 + alpha;
    q->b0 = ((1.0 - cw) * 0.5) / a0;
    q->b1 = (1.0 - cw) / a0;
    q->b2 = ((1.0 - cw) * 0.5) / a0;
    q->a1 = (-2.0 * cw) / a0;
    q->a2 = (1.0 - alpha) / a0;
    q->z1 = q->z2 = 0.0;
}

static void biquad_bandpass(Biquad *q, double fc, double bw, double sr) {
    double f = clampd(fc, 150.0, 0.45 * sr);
    double b = clampd(bw, 120.0, 0.8 * sr);
    double w0 = 2.0 * PI * f / sr;
    double r = clampd(exp(-PI * b / sr), 0.1, 0.992);
    q->a1 = -2.0 * r * cos(w0);
    q->a2 = r * r;
    double g = (1.0 - r * r) * fabs(sin(w0)) * 0.65;
    q->b0 = g;
    q->b1 = 0.0;
    q->b2 = -g;
}

static inline double biquad_step(Biquad *q, double x) {
    double y = q->b0 * x + q->z1;
    q->z1 = q->b1 * x - q->a1 * y + q->z2;
    q->z2 = q->b2 * x - q->a2 * y;
    return y;
}

/* Interpolate Dang & Honda (1994) MRI human nasal area curve across n_nose segments */
static void init_nasal_profile(double *nose_area, double *nose_refl, double *nose_trans, int n_nose) {
    for (int i = 0; i < n_nose; i++) {
        double pos = (n_nose > 1) ? ((double)i / (double)(n_nose - 1)) * 18.0 : 0.0;
        int idx = (int)floor(pos);
        if (idx >= 18) idx = 17;
        double f = pos - (double)idx;
        double a_cm2 = DANG_HONDA_NOSE_AREA[idx] * (1.0 - f) + DANG_HONDA_NOSE_AREA[idx + 1] * f;
        /* Convert cm^2 area to consistent diameter^2 units (area = d^2 = (4/pi)*A_cm2) */
        nose_area[i] = a_cm2 * (4.0 / PI);
    }
    for (int i = 0; i < n_nose - 1; i++) {
        double r = (nose_area[i] - nose_area[i + 1]) / (nose_area[i] + nose_area[i + 1] + 1e-12);
        nose_refl[i] = r;
        nose_trans[i] = sqrt(clampd(1.0 - r * r, 0.0, 1.0));
    }
}

/* VocalTractLab-derived tapered Piriform Fossa side-branch (blind end above larynx) */
static int init_piriform_profile(
    double tract_len, double piri_vol_cm3,
    double *piri_area, double *piri_refl, double *piri_trans
) {
    if (piri_vol_cm3 <= 0.01) {
        piri_area[0] = 0.0;
        return 0;
    }
    /* Female piriform sinus depth ~2.0 cm (Dang & Honda 1997), scaling with tract length -> ~4.0-4.6 kHz notch */
    double piri_len = clampd(2.00 * (tract_len / 15.6), 1.2, 3.0);
    int n_piri = (int)llround((double)N_TRACT * (piri_len / tract_len));
    if (n_piri < 4) n_piri = 4;
    if (n_piri > MAX_PIRIFORM) n_piri = MAX_PIRIFORM;

    /* Tapered cavity area: geometrically scale standard volume by (tract_len / 15.6)^3
     * so small vocal tracts (e.g. cat/bird) don't inherit an oversized human pocket. */
    double scale = clampd(tract_len / 15.6, 0.48, 2.05);
    double eff_vol = clampd(piri_vol_cm3, 0.05, 4.5) * scale * scale * scale;
    double max_area_d2 = (2.0 * eff_vol / piri_len) * (4.0 / PI);
    for (int i = 0; i < n_piri; i++) {
        double frac = 1.0 - ((double)i + 0.5) / (double)n_piri;
        piri_area[i] = clampd(max_area_d2 * frac, 0.04, 6.0);
    }
    for (int i = 0; i < n_piri - 1; i++) {
        double r = (piri_area[i] - piri_area[i + 1]) / (piri_area[i] + piri_area[i + 1] + 1e-12);
        piri_refl[i] = r;
        piri_trans[i] = sqrt(clampd(1.0 - r * r, 0.0, 1.0));
    }
    return n_piri;
}

/* VocalTractLab / Weibel subglottal trachea profile (below glottis -> bronchi -> lungs) */
static int init_trachea_profile(
    double tract_len, double trachea_len_cm,
    double *trach_area, double *trach_refl, double *trach_trans
) {
    if (trachea_len_cm <= 0.5) return 0;
    double tlen = clampd(trachea_len_cm, 6.0, 28.0);
    int n_trach = (int)llround((double)N_TRACT * (tlen / tract_len));
    if (n_trach < 8) n_trach = 8;
    if (n_trach > MAX_TRACHEA) n_trach = MAX_TRACHEA;

    /* Index 0 = directly below glottis (2.5 cm^2), expanding toward bronchi/lungs (3.0 -> 4.0 cm^2) */
    for (int i = 0; i < n_trach; i++) {
        double u = (double)i / (double)(n_trach - 1);
        double a_cm2 = (u > 0.85) ? (2.5 + 1.5 * ((u - 0.85) / 0.15)) : 2.5;
        trach_area[i] = a_cm2 * (4.0 / PI);
    }
    for (int i = 0; i < n_trach - 1; i++) {
        double r = (trach_area[i] - trach_area[i + 1]) / (trach_area[i] + trach_area[i + 1] + 1e-12);
        trach_refl[i] = r;
        trach_trans[i] = sqrt(clampd(1.0 - r * r, 0.0, 1.0));
    }
    return n_trach;
}

/* Two-mass vocal fold oscillator (dimensionless phase-scaled Ishizaka-Flanagan / Story-Titze) */
typedef struct {
    double x1, v1;    /* lower fold mass displacement & velocity */
    double x2, v2;    /* upper fold mass displacement & velocity */
    double phase;     /* auxiliary phase for whistle / syrinx / purr / noise modulation */
    double phase2;    /* secondary syrinx membrane phase */
    double phase_sub; /* ventricular (false fold) phase */
} FoldState;

static inline double fold_step(
    FoldState *f,
    double f0_hz,
    double p_sub,          /* effective subglottal pressure >= 0 */
    double x0,             /* resting glottal half-width: <0 pressed, ~0.08 modal, >0.45 breathy, >1.3 open */
    double mass_ratio,     /* m2 / m1 (~0.28) */
    double damping,        /* tissue damping zeta (~0.14) */
    double p_supra,        /* supraglottal back-pressure from tract segment 0 */
    double dt,
    double *out_area,
    double *out_reynolds
) {
    const double cal = 0.584;
    double omega = 2.0 * PI * clampd(f0_hz, 45.0, 900.0) * cal;
    double dtau = omega * dt;
    if (dtau > 0.12) dtau = 0.12;

    double m1 = 1.0;
    double m2 = clampd(mass_ratio, 0.12, 0.60);
    double k1 = 1.0;
    double k2 = 0.85 * m2;
    double kc = 0.48 * m2;

    double x01 = x0 - 0.22;
    double x02 = x0 - 0.16;

    double p_eff = clampd(p_sub - 0.10 * p_supra, 0.0, 2.5);
    double ab_fade = clampd(1.25 - x0 * 0.95, 0.0, 1.0);

    double a_min = 0.0;
    double v_close = 0.0;
    for (int sub = 0; sub < 2; sub++) {
        double h = 0.5 * dtau;
        double a1 = f->x1 > 0.0 ? f->x1 : 0.0;
        double a2 = f->x2 > 0.0 ? f->x2 : 0.0;
        a_min = a1 < a2 ? a1 : a2;

        double ratio = a_min / (a1 + 0.03);
        double p1 = p_eff * ab_fade * (1.0 - 1.38 * ratio * ratio);
        double p2 = p_eff * ab_fade * (a1 > a2 ? 0.15 : -0.18 * ratio);

        double col1 = f->x1 < 0.0 ? (-4.5 * k1 * f->x1) : 0.0;
        double col2 = f->x2 < 0.0 ? (-4.5 * k2 * f->x2) : 0.0;
        double r1 = 2.0 * damping * (f->x1 < 0.0 ? 2.4 : 1.0);
        double r2 = 2.0 * damping * m2 * (f->x2 < 0.0 ? 2.4 : 1.0);

        double sat1 = 0.14 * f->x1 * f->x1 * f->x1;
        double sat2 = 0.14 * m2 * f->x2 * f->x2 * f->x2;

        double acc1 = (-r1 * f->v1 - k1 * (f->x1 - x01) - kc * (f->x1 - f->x2) + col1 - sat1 + 1.55 * p1) / m1;
        double acc2 = (-r2 * f->v2 - k2 * (f->x2 - x02) - kc * (f->x2 - f->x1) + col2 - sat2 + 1.55 * p2) / m2;

        f->v1 += h * acc1;
        f->v2 += h * acc2;
        f->x1 += h * f->v1;
        f->x2 += h * f->v2;

        f->x1 = clampd(f->x1, -2.5, 4.0);
        f->x2 = clampd(f->x2, -2.5, 4.0);
        f->v1 = clampd(f->v1, -12.0, 12.0);
        f->v2 = clampd(f->v2, -12.0, 12.0);
    }

    double a1 = f->x1 > 0.0 ? f->x1 : 0.0;
    double a2 = f->x2 > 0.0 ? f->x2 : 0.0;
    a_min = a1 < a2 ? a1 : a2;
    v_close = a1 < a2 ? f->v1 : f->v2;

    double skew = clampd(1.0 - 0.30 * clampd(v_close, -1.2, 1.2), 0.55, 1.45);
    double flow = sqrt(p_eff) * pow(a_min, 0.85) * skew;
    *out_area = a_min;
    *out_reynolds = p_eff * clampd(a_min, 0.0, 1.8) * (0.20 + 0.80 * clampd((x0 + 0.05) * 1.4, 0.0, 1.6));
    return flow;
}

typedef struct {
    /* Anatomical constants (genome) */
    double tract_length_cm;
    double nose_length_cm;
    double fold_mass_ratio;
    double fold_damping;
    double tissue_loss;       /* per-segment wave absorption (~0.0032) */
    double lung_capacity_l;
    double purr_depth;
    double purr_hz;
    double syrinx_mix;
    double syrinx_ratio;
    double whistle_mode;
    double false_folds;
    double vibrato_cents;
    double vibrato_hz;
    /* v2 additions (from VocalTractLab + Klatt + Pink Trombone RE) */
    double trachea_length_cm; /* subglottal trachea length (~19.5 cm, 0 disables) */
    double piriform_vol_cm3;  /* paired piriform fossa volume (~1.4 cm^3, 0 disables) */
    double flutter;           /* Klatt 1990 4.7/7.1/12.7 Hz F0 flutter (~0.28) */
} BodyConfig;

int synth_body(
    const BodyConfig *cfg,
    int n_ctrl,
    double ctrl_dt,
    int sr_out,
    uint64_t seed,
    double init_lung_vol,
    const double *diam_oral,
    const double *velum,
    const double *f0_hz,
    const double *lung_drive,
    const double *glottis_x0,
    const double *turb_pos,
    const double *turb_gain,
    const double *turb_freq,
    const double *turb_bw,
    const double *burst_trigger,
    float *out_audio,
    int n_out,
    double *out_lung_vol,
    double *out_p_sub,
    double *out_p_oral,
    double *out_glottal_amp
) {
    if (!cfg || n_ctrl < 2 || n_out < 1) return -1;

    double tract_len = clampd(cfg->tract_length_cm, 7.5, 32.0);
    double nose_len  = clampd(cfg->nose_length_cm,  5.0, 26.0);
    double fw = (N_TRACT * SOUND_SPEED_CM_S) / tract_len;
    double dt = 1.0 / fw;

    int n_nose = (int)llround((double)N_TRACT * (nose_len / tract_len));
    if (n_nose < 14) n_nose = 14;
    if (n_nose > MAX_NOSE) n_nose = MAX_NOSE;

    /* MRI-measured Dang & Honda (1994) human nasal cavity profile */
    double nose_area[MAX_NOSE], nose_refl[MAX_NOSE - 1], nose_trans[MAX_NOSE - 1];
    init_nasal_profile(nose_area, nose_refl, nose_trans, n_nose);
    double sqrt_nose_end = sqrt(nose_area[n_nose - 1]);

    /* Piriform fossa side-branch (natural 3.8-4.8 kHz antiformant) */
    double piri_area[MAX_PIRIFORM], piri_refl[MAX_PIRIFORM - 1], piri_trans[MAX_PIRIFORM - 1];
    int n_piri = init_piriform_profile(tract_len, cfg->piriform_vol_cm3, piri_area, piri_refl, piri_trans);

    /* Subglottal trachea waveguide (chest resonance & transglottal acoustic coupling) */
    double trach_area[MAX_TRACHEA], trach_refl[MAX_TRACHEA - 1], trach_trans[MAX_TRACHEA - 1];
    int n_trach = init_trachea_profile(tract_len, cfg->trachea_length_cm, trach_area, trach_refl, trach_trans);

    /* Waveguide power-normalized traveling-wave buffers */
    double R[N_TRACT], L[N_TRACT], Rn[N_TRACT], Ln[N_TRACT];
    double NR[MAX_NOSE], NL[MAX_NOSE], NRn[MAX_NOSE], NLn[MAX_NOSE];
    double PR[MAX_PIRIFORM], PL[MAX_PIRIFORM], PRn[MAX_PIRIFORM], PLn[MAX_PIRIFORM];
    double TR[MAX_TRACHEA], TL[MAX_TRACHEA], TRn[MAX_TRACHEA], TLn[MAX_TRACHEA];
    memset(R, 0, sizeof(R)); memset(L, 0, sizeof(L));
    memset(NR, 0, sizeof(NR)); memset(NL, 0, sizeof(NL));
    memset(PR, 0, sizeof(PR)); memset(PL, 0, sizeof(PL));
    memset(TR, 0, sizeof(TR)); memset(TL, 0, sizeof(TL));

    double area[N_TRACT];
    double refl[N_TRACT - 1], trans[N_TRACT - 1];

    FoldState folds;
    memset(&folds, 0, sizeof(folds));
    folds.x1 = 0.12; folds.x2 = 0.16;

    Rng rng = { seed ? seed : 20260417ULL };

    Biquad aa_lip, aa_nose, asp_filt, turb_filt, inh_filt, auto_fric_filt;
    biquad_reset(&asp_filt); biquad_reset(&turb_filt); biquad_reset(&inh_filt); biquad_reset(&auto_fric_filt);
    biquad_lowpass(&aa_lip, 0.41 * sr_out, fw, 0.7071);
    biquad_lowpass(&aa_nose, 0.41 * sr_out, fw, 0.7071);
    biquad_bandpass(&asp_filt, 2200.0, 2200.0, fw);
    biquad_bandpass(&turb_filt, 4500.0, 2000.0, fw);
    biquad_bandpass(&inh_filt, 1650.0, 2200.0, fw);
    biquad_bandpass(&auto_fric_filt, 3800.0, 2800.0, fw);

    double lung_cap = clampd(cfg->lung_capacity_l, 0.8, 6.0);
    double lung_vol = clampd(init_lung_vol, 0.15 * lung_cap, lung_cap);
    double p_oral = 0.0;
    double prev_min_diam = 1.0;
    int prev_min_seg = 36;
    double burst_env = 0.0;
    int burst_seg = 36;
    double prev_lip_out = 0.0, prev_nose_out = 0.0;
    double prev_aa = 0.0;
    double wall_keep = clampd(1.0 - cfg->tissue_loss, 0.985, 0.9995);
    double nose_keep = wall_keep * 0.9985;
    double piri_keep = wall_keep * 0.9975;
    double trach_keep = clampd(wall_keep * 0.9965, 0.980, 0.998);
    double rad_c = exp(-2.0 * PI * 110.0 * dt);
    double flutter_lvl = clampd(cfg->flutter, 0.0, 2.0);

    double jit_lp = 0.0;
    double jit_alpha = 1.0 - exp(-2.0 * PI * 28.0 * dt);

    double total_dur = (double)(n_ctrl - 1) * ctrl_dt;
    int64_t ticks_total = (int64_t)ceil(total_dur * fw) + 2;

    double out_dt = 1.0 / (double)sr_out;
    int out_idx = 0;
    double next_out_t = 0.0;

    int last_ctrl_rec = -1;
    double glot_sq_sum = 0.0;
    int glot_sq_n = 0;
    double last_tf = -1.0, last_tb = -1.0;

    /* Precompute piriform junction static sqrt(a3) */
    double piri_a0 = (n_piri > 0) ? piri_area[0] : 0.0;
    double sqrt_piri_a0 = sqrt(piri_a0);

    for (int64_t tick = 0; tick < ticks_total && out_idx < n_out; tick++) {
        double t = (double)tick * dt;
        double cf = t / ctrl_dt;
        int ci = (int)cf;
        if (ci >= n_ctrl - 1) ci = n_ctrl - 2;
        double frac = clampd(cf - (double)ci, 0.0, 1.0);

        double c_f0    = f0_hz[ci]      + frac * (f0_hz[ci + 1]      - f0_hz[ci]);
        double c_drive = lung_drive[ci] + frac * (lung_drive[ci + 1] - lung_drive[ci]);
        double c_x0    = glottis_x0[ci] + frac * (glottis_x0[ci + 1] - glottis_x0[ci]);
        double c_vel   = velum[ci]      + frac * (velum[ci + 1]      - velum[ci]);
        double c_tpos  = turb_pos[ci]   + frac * (turb_pos[ci + 1]   - turb_pos[ci]);
        double c_tgain = turb_gain[ci]  + frac * (turb_gain[ci + 1]  - turb_gain[ci]);
        double c_tfreq = turb_freq[ci]  + frac * (turb_freq[ci + 1]  - turb_freq[ci]);
        double c_tbw   = turb_bw[ci]    + frac * (turb_bw[ci + 1]    - turb_bw[ci]);
        double c_btrig = burst_trigger[ci] + frac * (burst_trigger[ci + 1] - burst_trigger[ci]);

        double min_diam = 9.0;
        int min_seg = 36;
        if ((tick & 7) == 0) {
            const double *d0 = diam_oral + (size_t)ci * N_TRACT;
            const double *d1 = diam_oral + (size_t)(ci + 1) * N_TRACT;
            for (int i = 0; i < N_TRACT; i++) {
                double d = d0[i] + frac * (d1[i] - d0[i]);
                if (d < 0.002) d = 0.002;
                if (i >= 14 && d < min_diam) {
                    min_diam = d;
                    min_seg = i;
                }
                area[i] = d * d;
            }
            for (int i = 0; i < N_TRACT - 1; i++) {
                double r = (area[i] - area[i + 1]) / (area[i] + area[i + 1] + 1e-12);
                refl[i] = r;
                trans[i] = sqrt(clampd(1.0 - r * r, 0.0, 1.0));
            }
            nose_area[0] = c_vel * c_vel;
            {
                double r0 = (nose_area[0] - nose_area[1]) / (nose_area[0] + nose_area[1] + 1e-12);
                nose_refl[0] = r0;
                nose_trans[0] = sqrt(clampd(1.0 - r0 * r0, 0.0, 1.0));
            }

            if (fabs(c_tfreq - last_tf) > 40.0 || fabs(c_tbw - last_tb) > 40.0) {
                biquad_bandpass(&turb_filt, c_tfreq, c_tbw, fw);
                last_tf = c_tfreq; last_tb = c_tbw;
            }

            if (prev_min_diam < 0.06 && min_diam >= 0.06 && p_oral > 0.06) {
                burst_env = clampd(burst_env + p_oral * (0.9 + 0.5 * c_btrig), 0.0, 1.8);
                burst_seg = min_seg;
            }
            prev_min_diam = min_diam;
            prev_min_seg = min_seg;
        } else {
            min_diam = prev_min_diam;
            min_seg = prev_min_seg;
        }

        /* 1. LUNGS: real finite air reservoir + pressure + inspiratory refill */
        double p_sub = 0.0;
        double inhale_noise = 0.0;
        if (c_drive < -0.02) {
            double in_effort = -c_drive;
            double fill_rate = 1.65 * in_effort * (1.0 - 0.55 * (lung_vol / lung_cap));
            lung_vol = clampd(lung_vol + fill_rate * dt, 0.0, lung_cap);
            double n_in = biquad_step(&inh_filt, rng_white(&rng));
            inhale_noise = 0.095 * in_effort * n_in;
            p_sub = 0.0;
        } else if (c_drive > 0.0) {
            double reserve = clampd(lung_vol / (0.28 * lung_cap), 0.0, 1.0);
            double recoil = 0.88 + 0.22 * (lung_vol / lung_cap);
            p_sub = c_drive * reserve * recoil;
        }

        /* Intra-oral pressure buildup during complete occlusion (stops /p,b,t,d,k,g/) */
        if (min_diam < 0.06 && p_sub > 0.05) {
            p_oral += (p_sub - p_oral) * (dt / 0.012);
        } else {
            p_oral *= exp(-dt / 0.008);
        }
        if (c_btrig > 0.05 && min_diam >= 0.05 && burst_env < 0.25 * c_btrig) {
            burst_env += 0.30 * c_btrig * (dt / 0.003);
            burst_seg = (c_tpos >= 0.0) ? (int)clampd(llround(c_tpos), 14, N_TRACT - 1) : min_seg;
        }
        burst_env *= exp(-dt / 0.0065);

        /* 2. LARYNX: Two-mass vocal folds + Klatt (1990) 4.7/7.1/12.7 Hz flutter */
        jit_lp += jit_alpha * (rng_white(&rng) - jit_lp);
        double flutter_val = 0.0;
        if (flutter_lvl > 0.001) {
            double wt = 2.0 * PI * t;
            flutter_val = 0.0028 * flutter_lvl * (sin(12.7 * wt) + sin(7.1 * wt) + sin(4.7 * wt));
        }
        double f0_inst = c_f0 * (1.0 + flutter_val + 0.0018 * jit_lp);
        f0_inst *= (0.97 + 0.045 * clampd(p_sub, 0.0, 1.4));
        if (cfg->vibrato_cents > 0.1) {
            f0_inst *= pow(2.0, (cfg->vibrato_cents / 1200.0) * sin(2.0 * PI * cfg->vibrato_hz * t));
        }

        /* Acoustic pressure from subglottal trachea (returning wave TL[0]) couples to transglottal drive */
        double p_trach_ac = (n_trach > 0) ? clampd(0.14 * (TR[0] + TL[0]), -0.25, 0.25) : 0.0;
        double p_trans = clampd(p_sub + p_trach_ac - 0.65 * p_oral, 0.0, 2.0);
        double p_supra = R[0] + L[0];
        double g_area = 0.0, reynolds = 0.0;
        double flow = fold_step(
            &folds, f0_inst, p_trans, c_x0,
            cfg->fold_mass_ratio, cfg->fold_damping, p_supra, dt,
            &g_area, &reynolds
        );

        /* Drain lungs proportional to REAL glottal airflow (liters/sec) */
        if (p_sub > 0.0) {
            double drain_l_s = 0.34 * (flow + 0.38 * clampd(c_x0, 0.0, 1.5) * sqrt(p_sub));
            lung_vol = clampd(lung_vol - drain_l_s * dt, 0.0, lung_cap);
        }

        /* Biological animal laryngeal extensions (all 0 for default Zoe) */
        folds.phase += f0_inst * dt;
        if (folds.phase >= 1.0) folds.phase -= 1.0;

        if (cfg->whistle_mode > 0.001 && p_trans > 0.08 && c_x0 < 0.7) {
            double wh = 0.55 * sqrt(p_trans) * (0.5 - 0.5 * cos(2.0 * PI * folds.phase));
            flow = (1.0 - cfg->whistle_mode) * flow + cfg->whistle_mode * wh;
        }
        if (cfg->syrinx_mix > 0.001 && p_trans > 0.08 && c_x0 < 0.7) {
            folds.phase2 += f0_inst * cfg->syrinx_ratio * dt;
            if (folds.phase2 >= 1.0) folds.phase2 -= 1.0;
            double s2 = folds.phase2 < 0.55 ? sin(PI * folds.phase2 / 0.55) : 0.0;
            flow += cfg->syrinx_mix * sqrt(p_trans) * 0.7 * s2;
        }
        if (cfg->false_folds > 0.001 && p_trans > 0.08 && c_x0 < 0.7) {
            folds.phase_sub += 0.5 * f0_inst * dt;
            if (folds.phase_sub >= 1.0) folds.phase_sub -= 1.0;
            double subw = folds.phase_sub < 0.6 ? sin(PI * folds.phase_sub / 0.6) : 0.0;
            flow += cfg->false_folds * sqrt(p_trans) * 0.65 * subw;
        }
        if (cfg->purr_depth > 0.001 && (p_sub > 0.04 || c_drive < -0.02)) {
            double pm = 1.0 - cfg->purr_depth * 0.5 * (1.0 + sin(2.0 * PI * cfg->purr_hz * t));
            flow *= pm;
            inhale_noise *= pm;
        }

        double start_ramp = (t < 0.008) ? (t / 0.008) : 1.0;

        /* Glottal aspiration noise modulated by glottal cycle (Pink Trombone Glottis.js) */
        double glot_noise_mod = 0.75 + 0.50 * fmax(0.0, sin(2.0 * PI * folds.phase));
        double asp = biquad_step(&asp_filt, rng_white(&rng)) * (0.055 * reynolds * glot_noise_mod);
        double inv_sq0 = 1.0 / sqrt(area[0] + 0.05);
        double glottal_in = start_ramp * (0.55 * flow + asp + inhale_noise) * inv_sq0;

        glot_sq_sum += flow * flow;
        glot_sq_n++;

        /* 2b. SUBGLOTTAL TRACHEA WAVEGUIDE (chest resonance below vocal folds) */
        if (n_trach > 0) {
            double r_gl_sub = clampd(0.74 - 0.30 * clampd(g_area, 0.0, 1.2), 0.30, 0.78);
            TRn[0] = -0.65 * glottal_in + r_gl_sub * TL[0];
            for (int i = 0; i < n_trach - 1; i++) {
                double r = trach_refl[i], tr = trach_trans[i];
                TRn[i + 1] = (tr * TR[i] - r * TL[i + 1]) * trach_keep;
                TLn[i]     = (r * TR[i] + tr * TL[i + 1]) * trach_keep;
            }
            /* Softly damped bronchi/lung termination */
            TLn[n_trach - 1] = 0.52 * TR[n_trach - 1];
            memcpy(TR, TRn, (size_t)n_trach * sizeof(double));
            memcpy(TL, TLn, (size_t)n_trach * sizeof(double));
        }

        /* 3. POWER-NORMALIZED KELLY-LOCHBAUM VOCAL TRACT
         *    + PIRIFORM FOSSA 3-WAY JUNCTION (seg 5)
         *    + VELOPHARYNGEAL NASAL 3-WAY JUNCTION (seg 17) */
        double r_glot = clampd(0.78 - 0.35 * clampd(g_area, 0.0, 1.2), 0.30, 0.80);
        /* Gentle chest-trachea transmission through open glottis adds organic low-mid warmth */
        double sub_leak = (n_trach > 0) ? (0.09 * clampd(g_area, 0.0, 1.0) * TL[0]) : 0.0;
        Rn[0] = glottal_in + r_glot * L[0] + sub_leak;

        for (int i = 0; i < N_TRACT - 1; i++) {
            if (i == NOSE_START || (n_piri > 0 && i == PIRIFORM_START)) continue;
            double r = refl[i], tr = trans[i];
            Rn[i + 1] = (tr * R[i] - r * L[i + 1]) * wall_keep;
            Ln[i]     = (r * R[i] + tr * L[i + 1]) * wall_keep;
        }

        /* 3a. Piriform Fossa passive Householder 3-way junction at seg 5 */
        if (n_piri > 0) {
            double a1 = area[PIRIFORM_START];
            double a2 = area[PIRIFORM_START + 1];
            double inv_s = 1.0 / sqrt(a1 + a2 + piri_a0 + 1e-12);
            double u1 = sqrt(a1) * inv_s;
            double u2 = sqrt(a2) * inv_s;
            double u3 = sqrt_piri_a0 * inv_s;
            double ddot = 2.0 * (u1 * R[PIRIFORM_START] + u2 * L[PIRIFORM_START + 1] + u3 * PL[0]);
            Ln[PIRIFORM_START]     = (u1 * ddot - R[PIRIFORM_START]) * wall_keep;
            Rn[PIRIFORM_START + 1] = (u2 * ddot - L[PIRIFORM_START + 1]) * wall_keep;
            PRn[0]                 = (u3 * ddot - PL[0]) * piri_keep;

            for (int i = 0; i < n_piri - 1; i++) {
                double r = piri_refl[i], tr = piri_trans[i];
                PRn[i + 1] = (tr * PR[i] - r * PL[i + 1]) * piri_keep;
                PLn[i]     = (r * PR[i] + tr * PL[i + 1]) * piri_keep;
            }
            /* Blind closed end at bottom of piriform sinus (positive pressure reflection!) */
            PLn[n_piri - 1] = 0.90 * PR[n_piri - 1];
            memcpy(PR, PRn, (size_t)n_piri * sizeof(double));
            memcpy(PL, PLn, (size_t)n_piri * sizeof(double));
        }

        /* 3b. Velopharyngeal passive Householder 3-way junction at seg 17 */
        {
            double a1 = area[NOSE_START];
            double a2 = area[NOSE_START + 1];
            double a3 = nose_area[0];
            double inv_s = 1.0 / sqrt(a1 + a2 + a3 + 1e-12);
            double u1 = sqrt(a1) * inv_s;
            double u2 = sqrt(a2) * inv_s;
            double u3 = sqrt(a3) * inv_s;
            double ddot = 2.0 * (u1 * R[NOSE_START] + u2 * L[NOSE_START + 1] + u3 * NL[0]);
            Ln[NOSE_START]     = (u1 * ddot - R[NOSE_START]) * wall_keep;
            Rn[NOSE_START + 1] = (u2 * ddot - L[NOSE_START + 1]) * wall_keep;
            NRn[0]             = (u3 * ddot - NL[0]) * wall_keep;
        }

        /* Nasal tract internal 2-way orthogonal junctions */
        for (int i = 0; i < n_nose - 1; i++) {
            double r = nose_refl[i], tr = nose_trans[i];
            NRn[i + 1] = (tr * NR[i] - r * NL[i + 1]) * nose_keep;
            NLn[i]     = (r * NR[i] + tr * NL[i + 1]) * nose_keep;
        }

        double r_lip_wave  = R[N_TRACT - 1];
        double r_nose_wave = NR[n_nose - 1];
        Ln[N_TRACT - 1] = -0.84 * r_lip_wave;
        NLn[n_nose - 1] = -0.86 * r_nose_wave;

        double lip_out  = sqrt(area[N_TRACT - 1]) * r_lip_wave;
        double nose_out = sqrt_nose_end * r_nose_wave;

        /* 4. AEROACOUSTIC FRICATIVE TURBULENCE & PLOSIVE BURST INJECTION IN TUBE */
        if (c_tgain > 0.005 && p_sub > 0.04) {
            int seg = (c_tpos >= 0.0) ? (int)clampd(llround(c_tpos), 8, N_TRACT - 1) : min_seg;
            double tn = biquad_step(&turb_filt, rng_white(&rng));
            double mod = (c_x0 < 0.4) ? (0.65 + 0.55 * clampd(flow, 0.0, 1.5)) : 1.0;
            double inj = 0.16 * c_tgain * sqrt(p_sub) * mod * tn;
            Rn[seg] += inj;
            if (seg > 0) Ln[seg - 1] -= 0.45 * inj;
        } else if (p_sub > 0.08 && min_diam > 0.07 && min_diam < 0.44 && min_seg >= 20) {
            /* Pink-Trombone automatic Reynolds constriction turbulence for live sculpting */
            double thin = clampd((0.44 - min_diam) * 4.5, 0.0, 1.0);
            double open = clampd((min_diam - 0.07) * 10.0, 0.0, 1.0);
            double auto_g = thin * open;
            if (auto_g > 0.01) {
                double tn = biquad_step(&auto_fric_filt, rng_white(&rng));
                double inj = 0.13 * auto_g * sqrt(p_sub) * glot_noise_mod * tn;
                Rn[min_seg] += inj;
                if (min_seg > 0) Ln[min_seg - 1] -= 0.45 * inj;
            }
        }
        if (burst_env > 0.005) {
            int bseg = burst_seg;
            if (bseg < 14) bseg = 14;
            if (bseg >= N_TRACT) bseg = N_TRACT - 1;
            double bn = biquad_step(&turb_filt, rng_white(&rng));
            double binj = 0.075 * burst_env * (0.75 * bn + 0.25 * rng_white(&rng));
            Rn[bseg] += binj;
        }

        /* Commit waveguide tick */
        memcpy(R, Rn, sizeof(R));
        memcpy(L, Ln, sizeof(L));
        memcpy(NR, NRn, (size_t)n_nose * sizeof(double));
        memcpy(NL, NLn, (size_t)n_nose * sizeof(double));

        /* 5. LIP & NOSTRIL RADIATION (+6 dB/oct physical monopole derivative, fc ~ 110 Hz) */
        double rad_lip  = (lip_out  - rad_c * prev_lip_out)  * 4.0;
        double rad_nose = (nose_out - rad_c * prev_nose_out) * 4.0;
        prev_lip_out  = lip_out;
        prev_nose_out = nose_out;

        double y_lip  = biquad_step(&aa_lip, rad_lip);
        double y_nose = biquad_step(&aa_nose, rad_nose);
        double y_now = y_lip + 0.65 * y_nose;

        while (out_idx < n_out && next_out_t <= t) {
            double alpha = (tick > 0) ? clampd(1.0 - (t - next_out_t) / dt, 0.0, 1.0) : 1.0;
            out_audio[out_idx++] = (float)(prev_aa + alpha * (y_now - prev_aa));
            next_out_t = (double)out_idx * out_dt;
        }
        prev_aa = y_now;

        if (ci > last_ctrl_rec && ci < n_ctrl) {
            if (out_lung_vol)    out_lung_vol[ci]    = lung_vol;
            if (out_p_sub)       out_p_sub[ci]       = p_sub;
            if (out_p_oral)      out_p_oral[ci]      = p_oral;
            if (out_glottal_amp) out_glottal_amp[ci] = glot_sq_n > 0 ? sqrt(glot_sq_sum / glot_sq_n) : 0.0;
            glot_sq_sum = 0.0;
            glot_sq_n = 0;
            last_ctrl_rec = ci;
        }
    }

    for (int i = last_ctrl_rec + 1; i < n_ctrl; i++) {
        if (out_lung_vol)    out_lung_vol[i]    = lung_vol;
        if (out_p_sub)       out_p_sub[i]       = 0.0;
        if (out_p_oral)      out_p_oral[i]      = p_oral;
        if (out_glottal_amp) out_glottal_amp[i] = 0.0;
    }
    while (out_idx < n_out) {
        out_audio[out_idx++] = 0.0f;
    }
    return 0;
}

/*
 * Static impulse response (v2: includes optional piriform fossa volume + MRI nasal tract).
 */
int tract_impulse_response_v2(
    double tract_length_cm,
    double nose_length_cm,
    double tissue_loss,
    double piriform_vol_cm3,
    const double *diam_oral,
    double velum,
    int sr_out,
    float *out_ir,
    int n_out
) {
    double tract_len = clampd(tract_length_cm, 7.5, 32.0);
    double nose_len  = clampd(nose_length_cm,  5.0, 26.0);
    double fw = (N_TRACT * SOUND_SPEED_CM_S) / tract_len;
    double dt = 1.0 / fw;
    int n_nose = (int)llround((double)N_TRACT * (nose_len / tract_len));
    if (n_nose < 14) n_nose = 14;
    if (n_nose > MAX_NOSE) n_nose = MAX_NOSE;

    double area[N_TRACT], refl[N_TRACT - 1], trans[N_TRACT - 1];
    for (int i = 0; i < N_TRACT; i++) {
        double d = diam_oral[i] < 0.002 ? 0.002 : diam_oral[i];
        area[i] = d * d;
    }
    for (int i = 0; i < N_TRACT - 1; i++) {
        double r = (area[i] - area[i + 1]) / (area[i] + area[i + 1] + 1e-12);
        refl[i] = r;
        trans[i] = sqrt(clampd(1.0 - r * r, 0.0, 1.0));
    }

    double nose_area[MAX_NOSE], nose_refl[MAX_NOSE - 1], nose_trans[MAX_NOSE - 1];
    init_nasal_profile(nose_area, nose_refl, nose_trans, n_nose);
    nose_area[0] = velum * velum;
    {
        double r0 = (nose_area[0] - nose_area[1]) / (nose_area[0] + nose_area[1] + 1e-12);
        nose_refl[0] = r0;
        nose_trans[0] = sqrt(clampd(1.0 - r0 * r0, 0.0, 1.0));
    }
    double sqrt_lip_end = sqrt(area[N_TRACT - 1]);
    double sqrt_nose_end = sqrt(nose_area[n_nose - 1]);

    double piri_area[MAX_PIRIFORM], piri_refl[MAX_PIRIFORM - 1], piri_trans[MAX_PIRIFORM - 1];
    int n_piri = init_piriform_profile(tract_len, piriform_vol_cm3, piri_area, piri_refl, piri_trans);
    double piri_a0 = (n_piri > 0) ? piri_area[0] : 0.0;
    double sqrt_piri_a0 = sqrt(piri_a0);

    double R[N_TRACT], L[N_TRACT], Rn[N_TRACT], Ln[N_TRACT];
    double NR[MAX_NOSE], NL[MAX_NOSE], NRn[MAX_NOSE], NLn[MAX_NOSE];
    double PR[MAX_PIRIFORM], PL[MAX_PIRIFORM], PRn[MAX_PIRIFORM], PLn[MAX_PIRIFORM];
    memset(R, 0, sizeof(R)); memset(L, 0, sizeof(L));
    memset(NR, 0, sizeof(NR)); memset(NL, 0, sizeof(NL));
    memset(PR, 0, sizeof(PR)); memset(PL, 0, sizeof(PL));

    Biquad aa;
    biquad_lowpass(&aa, 0.41 * sr_out, fw, 0.7071);
    double wall_keep = clampd(1.0 - tissue_loss, 0.985, 0.9995);
    double nose_keep = wall_keep * 0.9985;
    double piri_keep = wall_keep * 0.9975;
    double out_dt = 1.0 / (double)sr_out;
    double next_t = 0.0, prev_y = 0.0;
    int out_idx = 0;
    int64_t ticks = (int64_t)ceil(((double)n_out / sr_out) * fw) + 4;

    for (int64_t tick = 0; tick < ticks && out_idx < n_out; tick++) {
        double t = (double)tick * dt;
        Rn[0] = (tick == 0 ? 1.0 : 0.0) + 0.75 * L[0];
        for (int i = 0; i < N_TRACT - 1; i++) {
            if (i == NOSE_START || (n_piri > 0 && i == PIRIFORM_START)) continue;
            double r = refl[i], tr = trans[i];
            Rn[i + 1] = (tr * R[i] - r * L[i + 1]) * wall_keep;
            Ln[i]     = (r * R[i] + tr * L[i + 1]) * wall_keep;
        }
        if (n_piri > 0) {
            double a1 = area[PIRIFORM_START], a2 = area[PIRIFORM_START + 1];
            double inv_s = 1.0 / sqrt(a1 + a2 + piri_a0 + 1e-12);
            double u1 = sqrt(a1) * inv_s, u2 = sqrt(a2) * inv_s, u3 = sqrt_piri_a0 * inv_s;
            double ddot = 2.0 * (u1 * R[PIRIFORM_START] + u2 * L[PIRIFORM_START + 1] + u3 * PL[0]);
            Ln[PIRIFORM_START]     = (u1 * ddot - R[PIRIFORM_START]) * wall_keep;
            Rn[PIRIFORM_START + 1] = (u2 * ddot - L[PIRIFORM_START + 1]) * wall_keep;
            PRn[0]                 = (u3 * ddot - PL[0]) * piri_keep;
            for (int i = 0; i < n_piri - 1; i++) {
                double r = piri_refl[i], tr = piri_trans[i];
                PRn[i + 1] = (tr * PR[i] - r * PL[i + 1]) * piri_keep;
                PLn[i]     = (r * PR[i] + tr * PL[i + 1]) * piri_keep;
            }
            PLn[n_piri - 1] = 0.90 * PR[n_piri - 1];
            memcpy(PR, PRn, (size_t)n_piri * sizeof(double));
            memcpy(PL, PLn, (size_t)n_piri * sizeof(double));
        }
        {
            double a1 = area[NOSE_START], a2 = area[NOSE_START + 1], a3 = nose_area[0];
            double inv_s = 1.0 / sqrt(a1 + a2 + a3 + 1e-12);
            double u1 = sqrt(a1) * inv_s, u2 = sqrt(a2) * inv_s, u3 = sqrt(a3) * inv_s;
            double ddot = 2.0 * (u1 * R[NOSE_START] + u2 * L[NOSE_START + 1] + u3 * NL[0]);
            Ln[NOSE_START]     = (u1 * ddot - R[NOSE_START]) * wall_keep;
            Rn[NOSE_START + 1] = (u2 * ddot - L[NOSE_START + 1]) * wall_keep;
            NRn[0]             = (u3 * ddot - NL[0]) * wall_keep;
        }
        for (int i = 0; i < n_nose - 1; i++) {
            double r = nose_refl[i], tr = nose_trans[i];
            NRn[i + 1] = (tr * NR[i] - r * NL[i + 1]) * nose_keep;
            NLn[i]     = (r * NR[i] + tr * NL[i + 1]) * nose_keep;
        }
        double lip_w = R[N_TRACT - 1], nose_w = NR[n_nose - 1];
        Ln[N_TRACT - 1] = -0.84 * lip_w;
        NLn[n_nose - 1] = -0.86 * nose_w;
        memcpy(R, Rn, sizeof(R)); memcpy(L, Ln, sizeof(L));
        memcpy(NR, NRn, (size_t)n_nose * sizeof(double));
        memcpy(NL, NLn, (size_t)n_nose * sizeof(double));

        double y = biquad_step(&aa, sqrt_lip_end * lip_w + 0.65 * sqrt_nose_end * nose_w);
        while (out_idx < n_out && next_t <= t) {
            double alpha = (tick > 0) ? clampd(1.0 - (t - next_t) / dt, 0.0, 1.0) : 1.0;
            out_ir[out_idx++] = (float)(prev_y + alpha * (y - prev_y));
            next_t = (double)out_idx * out_dt;
        }
        prev_y = y;
    }
    return 0;
}

/* Backwards-compatible impulse response entrypoint (zero piriform override) */
int tract_impulse_response(
    double tract_length_cm,
    double nose_length_cm,
    double tissue_loss,
    const double *diam_oral,
    double velum,
    int sr_out,
    float *out_ir,
    int n_out
) {
    return tract_impulse_response_v2(
        tract_length_cm, nose_length_cm, tissue_loss, 0.0,
        diam_oral, velum, sr_out, out_ir, n_out
    );
}
