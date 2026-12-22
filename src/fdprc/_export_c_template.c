#include "fdprc_model.h"
#include <math.h>

/* MODEL_CONSTANTS */

static double clamp(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

#if FAST_TANH
/* Cubic Hermite on a 1/128 grid with precomputed coefficients. */
static double fast_tanh(double x) {
    double a = fabs(x), u, v, r;
    const double *c;
    int k;
    if (a > 5.0) return tanh(x);
    if (a == 5.0) return x < 0 ? -TANH_FIVE : TANH_FIVE;
    u = a * 128.0; k = (int)u; v = u - k;
    c = &tanh_coefficients[4*k];
    r = ((c[3]*v + c[2])*v + c[1])*v + c[0];
    return x < 0 ? -r : r;
}
#else
#define fast_tanh tanh
#endif

static int normalize_healed(double *real, double *imag) {
    double norm = 0.0, inverse;
    int i;
    for (i = 0; i < FD_DIM; ++i) norm += real[i]*real[i] + imag[i]*imag[i];
    norm = sqrt(norm);
    if (!isfinite(norm) || norm < 1e-12) return 0;
    inverse = 1.0 / norm;
    for (i = 0; i < FD_DIM; ++i) { real[i] *= inverse; imag[i] *= inverse; }
    return 1;
}

void fdprc_init(FDPRCState *s) {
    int i;
    *s = (FDPRCState){0};
    for (i = 0; i < FD_DIM; ++i) {
        s->real[i] = initial_real[i]; s->imag[i] = initial_imag[i];
        s->ref_real[i] = healing_real[i]; s->ref_imag[i] = healing_imag[i];
    }
}

double fdprc_step_double(FDPRCState *s, double raw_input) {
    const double phi = 1.6180339887498948482;
    double x = raw_input, prediction, innovation, scale, threshold, gate;
    double accepted, delta, variance, z, total, weight_sum, drive, distance;
    double state_scale, excess, strength, weight, fraction, folded, fib;
    double obs[96], f[46], sum, output;
#if FORECAST
    double forecast_sum;
#endif
    unsigned long long t = s->step;
    int i, j;
#if ADVANCE_GATED_HISTORY
    int current_flatline, local_prediction = 1;
    double history_bound;
#if FORECAST
    local_prediction = (t == 0);
#endif
#endif
    if (!isfinite(x)) return NAN;
#if FORECAST
    if (t > 0) prediction = s->forecast;
    else
#endif
    if (s->accepted_count == 0) prediction = 0.0;
    else if (s->accepted_count == 1) prediction = s->accepted[2];
    else if (s->accepted_count == 2) prediction = 2*s->accepted[2]-s->accepted[1];
    else prediction = 3*s->accepted[2]-3*s->accepted[1]+s->accepted[0];
#if FORECAST && FLAT_DAMPING_ON && FLAT_WINDOW > 0
    if (t > 0) {
        if (s->flat_count && fabs(x - s->flat_anchor) <= FLAT_TOL) {
            if (s->flat_count + 1 >= FLAT_WINDOW && s->input_observations >= WARMUP)
                prediction = FLAT_DAMPING*prediction + (1.0 - FLAT_DAMPING)*s->run_forecast;
        } else s->run_forecast = prediction;
    }
#endif
    if (FLAT_WINDOW) {
        if (s->flat_count && fabs(x - s->flat_anchor) <= FLAT_TOL) s->flat_count++;
        else { s->flat_anchor = x; s->flat_count = 1; }
    }
#if ADVANCE_GATED_HISTORY
#if FLAT_WINDOW > 0
    current_flatline = s->flat_count >= FLAT_WINDOW && s->input_observations >= WARMUP;
#else
    current_flatline = 0;
#endif
#endif
    innovation = fabs(x - prediction);
#if FLAT_WINDOW > 0
    if (s->flat_count >= FLAT_WINDOW && s->input_observations >= WARMUP) {
        gate = 1.0;
    } else {
#endif
        scale = fmax(sqrt(fmax(s->input_var, 0.0)), 0.02);
        threshold = s->input_innov_mean + K_GATE * scale;
        gate = 0.0;
        if (s->input_observations >= WARMUP) {
            double logit = clamp((innovation-threshold)/scale, -60.0, 60.0);
#if STEP_GUARD
            if (t > 0) {
                double step_logit = clamp(
                    (fabs(x - s->delays[0]) - STEP_THRESHOLD)/scale, -60.0, 60.0);
                logit = fmin(logit, step_logit);
            }
#endif
            gate = 1.0/(1.0 + exp(-logit));
        }
        if (gate < 0.5) {
            double bounded = fmin(innovation, s->input_innov_mean + 3.0*scale);
            delta = bounded - s->input_innov_mean;
            s->input_innov_mean += ALPHA * delta;
            s->input_var = (1-ALPHA) * (s->input_var + ALPHA*delta*delta);
            s->input_observations++;
#if FLAT_WINDOW > 0
        }
#endif
    }
#if ADVANCE_GATED_HISTORY
    history_bound = fmax(STEP_THRESHOLD,
                         s->input_innov_mean + 3.0*fmax(sqrt(fmax(s->input_var, 0.0)), 0.02));
    if (!current_flatline && s->was_flatline && s->gated_streak >= 3
            && s->gated_anchor_valid && local_prediction && gate >= 0.5
            && fabs(x - s->gated_anchor) <= history_bound) gate = 0.0;
    s->was_flatline = current_flatline;
    if (gate >= 0.5) {
        if (s->gated_streak < 3) s->gated_streak++;
    } else s->gated_streak = 0;
    if (s->gated_streak >= 3 && local_prediction && s->gated_anchor_valid) {
        if (s->accepted_count >= 2)
            prediction = s->accepted[2] + 0.5*(s->accepted[2] - s->accepted[1]);
        prediction = clamp(prediction, s->gated_anchor - history_bound,
                           s->gated_anchor + history_bound);
    }
#endif
    accepted = x*(1.0-gate) + prediction*gate;
    if (gate < 0.5) {
        s->accepted[0] = s->accepted[1]; s->accepted[1] = s->accepted[2];
        s->accepted[2] = x;
        if (s->accepted_count < 3) s->accepted_count++;
#if ADVANCE_GATED_HISTORY
        s->gated_anchor = x; s->gated_anchor_valid = 1;
#endif
    }
#if ADVANCE_GATED_HISTORY
    else if (s->gated_streak >= 3 && local_prediction) {
        s->accepted[0] = s->accepted[1]; s->accepted[1] = s->accepted[2];
        s->accepted[2] = prediction;
        if (s->accepted_count < 3) s->accepted_count++;
    }
#endif
    s->input_count++;
    delta = accepted - s->input_mean;
    s->input_mean += delta / s->input_count;
    s->input_m2 += delta * (accepted - s->input_mean);
    variance = s->input_m2 / (s->input_count > 1 ? s->input_count-1 : 1);
    z = clamp((accepted - s->input_mean) / sqrt(fmax(variance, 1e-8)), -5, 5);
    s->z_history[t % FD_HISTORY] = z;
    total = z; weight_sum = 1.0;
    for (i = 0; i < FD_TAPS; ++i) {
        if (t >= (unsigned)taps[i]) {
            weight = 1.0 / (i + 2.0);
            total += s->z_history[(t - taps[i]) % FD_HISTORY] * weight;
            weight_sum += weight;
        }
    }
    drive = fast_tanh(total / weight_sum * INPUT_SCALE);
    for (i = 0; i < FD_DIM; ++i) {
        double ar = s->real[i]-initial_real[i], ai = s->imag[i]-initial_imag[i];
        double tr = initial_real[i] + (win_real[i]*drive + 2*wquad_real[i]*drive*drive)/sqrt(FD_DIM);
        double ti = initial_imag[i] + (win_imag[i]*drive + 2*wquad_imag[i]*drive*drive)/sqrt(FD_DIM);
        s->real[i] = initial_real[i] + pole_real[i]*ar - pole_imag[i]*ai + GAIN*(tr-initial_real[i]);
        s->imag[i] = initial_imag[i] + pole_real[i]*ai + pole_imag[i]*ar + GAIN*(ti-initial_imag[i]);
    }
    if (!normalize_healed(s->real, s->imag)) return NAN;
    distance = 0.0;
    for (i = 0; i < FD_DIM; ++i) {
        double r = s->real[i]-s->ref_real[i], im = s->imag[i]-s->ref_imag[i];
        distance += r*r + im*im;
    }
    distance = sqrt(distance);
    state_scale = fmax(sqrt(fmax(s->state_var, 0)), 0.02);
    threshold = s->state_mean + STATE_THRESHOLD*state_scale;
    excess = fmax(gate, s->state_observations >= WARMUP ? (distance-threshold)/state_scale : 0);
    if (excess > 0) {
        strength = -expm1(-GAMMA_HEAL*excess);
        for (i = 0; i < FD_DIM; ++i) {
            s->real[i] += strength*(s->ref_real[i]-s->real[i]);
            s->imag[i] += strength*(s->ref_imag[i]-s->imag[i]);
        }
    } else {
        s->state_observations++;
        if (s->state_observations <= WARMUP) {
            weight = 1.0/s->state_observations;
        } else {
            fraction = (double)t * phi;
            fraction -= floor(fraction);
            folded = fraction * phi;
            if (folded >= 1.0) folded -= 1.0;
            fib = ((t % 2) ? phi : 1.0)*(1.0-folded);
            weight = 0.05*(0.5+0.5*fib/phi);
        }
        delta = distance - s->state_mean;
        s->state_mean += weight*delta;
        s->state_var = (1-weight)*(s->state_var + weight*delta*delta);
        for (i = 0; i < FD_DIM; ++i) {
            s->ref_real[i] += weight*(s->real[i]-s->ref_real[i]);
            s->ref_imag[i] += weight*(s->imag[i]-s->ref_imag[i]);
        }
    }
    if (!normalize_healed(s->real, s->imag)) return NAN;
    for (i = 0; i < FD_DIM; ++i) {
        double r = s->real[i]*sqrt(FD_DIM), im = s->imag[i]*sqrt(FD_DIM);
        obs[i] = r; obs[32+i] = im; obs[64+i] = r*r+im*im;
    }
    for (i = 0; i < 16; ++i) {
        double a = 0, b = 0;
        for (j = 0; j < 3; ++j) {
            double u = obs[3*i+j], v = obs[95-3*i-j];
            a += 0.5*(u-v); b += u*v;
        }
        f[i] = a/3; f[16+i] = b/3;
    }
    for (i = 9; i > 0; --i) s->delays[i] = s->delays[i-1];
    s->delays[0] = accepted;
    for (i = 0; i < 10; ++i) f[32+i] = s->delays[i];
    f[42] = accepted*s->delays[1]; f[43] = accepted*s->delays[3];
    f[44] = accepted*s->delays[5]; f[45] = accepted*s->delays[9];
    sum = 0.0;
#if FORECAST
    forecast_sum = 0.0;
#endif
    for (i = 0; i < 46; ++i) {
        double q = fast_tanh(clamp((f[i]-feature_mean[i])/feature_std[i], -5, 5));
        sum += readout_w[i] * q;
#if FORECAST
        forecast_sum += forecast_w[i] * q;
#endif
    }
#if FORECAST
    s->forecast = forecast_sum + FORECAST_BIAS;
#endif
    output = sum + READOUT_BIAS;
    s->step++;
    return output;
}

float fdprc_step(FDPRCState *s, float raw_input) {
    return (float)fdprc_step_double(s, (double)raw_input);
}

void fdprc_process(FDPRCState *s, const float *input, float *output, unsigned long n) {
    unsigned long i;
    for (i = 0; i < n; ++i) output[i] = fdprc_step(s, input[i]);
}

void fdprc_process_double(FDPRCState *s, const double *input, double *output, unsigned long n) {
    unsigned long i;
    for (i = 0; i < n; ++i) output[i] = fdprc_step_double(s, input[i]);
}

unsigned long fdprc_state_size(void) { return (unsigned long)sizeof(FDPRCState); }
