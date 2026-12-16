/* Zero-dependency C99 runtime for SONAPSE-SUPERMIX-TRANSFER (INT4 + LinearAdapter + RecurrentHead) */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define OBS_DIM 16
#define ENC_HID 24
#define LAT_DIM 12
#define POL_HID 24
#define ACT_DIM 4

typedef struct {
    int8_t W1[OBS_DIM * ENC_HID];
    float s_W1;
    float b1[ENC_HID];
    int8_t W2[ENC_HID * LAT_DIM];
    float s_W2;
    float b2[LAT_DIM];
    float W_ad[LAT_DIM * LAT_DIM];
    float b_ad[LAT_DIM];
    int8_t Wz[LAT_DIM * POL_HID];
    float s_Wz;
    int8_t Wh[POL_HID * POL_HID];
    float s_Wh;
    float bh[POL_HID];
    int8_t Wo[POL_HID * ACT_DIM];
    float s_Wo;
    float bo[ACT_DIM];
} SonapseModel;

static inline float tanhf_fast(float x) {
    return tanhf(x);
}

void sonapse_step(const SonapseModel *m, const float *obs, float *h_state, float *logits_out, int *action_out) {
    float h_enc[ENC_HID];
    float z[LAT_DIM];
    float z_ad[LAT_DIM];
    float h_new[POL_HID];

    for (int j = 0; j < ENC_HID; ++j) {
        float acc = m->b1[j];
        for (int i = 0; i < OBS_DIM; ++i) {
            acc += obs[i] * ((float)m->W1[i * ENC_HID + j] * m->s_W1);
        }
        h_enc[j] = tanhf_fast(acc);
    }
    for (int j = 0; j < LAT_DIM; ++j) {
        float acc = m->b2[j];
        for (int i = 0; i < ENC_HID; ++i) {
            acc += h_enc[i] * ((float)m->W2[i * LAT_DIM + j] * m->s_W2);
        }
        z[j] = tanhf_fast(acc);
    }
    for (int j = 0; j < LAT_DIM; ++j) {
        float acc = m->b_ad[j];
        for (int i = 0; i < LAT_DIM; ++i) {
            acc += z[i] * m->W_ad[i * LAT_DIM + j];
        }
        z_ad[j] = acc;
    }
    for (int j = 0; j < POL_HID; ++j) {
        float acc = m->bh[j];
        for (int i = 0; i < LAT_DIM; ++i) {
            acc += z_ad[i] * ((float)m->Wz[i * POL_HID + j] * m->s_Wz);
        }
        for (int i = 0; i < POL_HID; ++i) {
            acc += h_state[i] * ((float)m->Wh[i * POL_HID + j] * m->s_Wh);
        }
        h_new[j] = tanhf_fast(acc);
    }
    memcpy(h_state, h_new, sizeof(h_new));

    int best_a = 0;
    float best_v = -1e30f;
    for (int j = 0; j < ACT_DIM; ++j) {
        float acc = m->bo[j];
        for (int i = 0; i < POL_HID; ++i) {
            acc += h_state[i] * ((float)m->Wo[i * ACT_DIM + j] * m->s_Wo);
        }
        logits_out[j] = acc;
        if (acc > best_v) {
            best_v = acc;
            best_a = j;
        }
    }
    *action_out = best_a;
}

int main(void) {
    SonapseModel m;
    memset(&m, 0, sizeof(m));
    m.s_W1 = 1.0f; m.s_W2 = 1.0f; m.s_Wz = 1.0f; m.s_Wh = 1.0f; m.s_Wo = 1.0f;
    float obs[OBS_DIM] = {0};
    float h[POL_HID] = {0};
    float logits[ACT_DIM] = {0};
    int action = 0;
    sonapse_step(&m, obs, h, logits, &action);
    printf("SONAPSE C99 runtime smoke test OK: action=%d logits=[%.6f, %.6f, %.6f, %.6f]\n",
           action, logits[0], logits[1], logits[2], logits[3]);
    return 0;
}
