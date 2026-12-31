/* Training loop of scripts/domain_generalization.py (one small network per call). cc -O3 -march=native -ffast-math -shared -fPIC
   feature layer F -> H ReLU; predictor H -> H ReLU -> 1 sigmoid (MSE); domain classifier H -> H ReLU -> K behind gradient reversal.
   kind 0 = MLP, 1 = DG-DANN, 2 = DResNet (common + biased feature weights per training subject), 3 = DANN-calib. Adam. */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define H 64                                                /* hidden units */
#define B 256                                               /* batch */
#define KS 32                                               /* domain outputs, padded */
#define IN static inline __attribute__((always_inline))
typedef float M[B * H] __attribute__((aligned(64)));

/* O[q] = X[q] W + b */
IN void mul(const float *X, int n, const float *restrict W, const float *restrict b, float *restrict O, const int w, int nb) {
    for (int q = 0; q < nb; q++) {
        float a[H] __attribute__((aligned(64))); const float *x = X + q * n;
        for (int j = 0; j < w; j++) a[j] = b ? b[j] : 0;
        for (int i = 0; i < n; i++) { const float xi = x[i], *r = W + i * w; for (int j = 0; j < w; j++) a[j] += xi * r[j]; }
        for (int j = 0; j < w; j++) O[q * w + j] = a[j];
    }
}
/* G += X' D and g += sum of the rows of D, eight samples at a time */
IN void acc(const float *X, int n, const float *restrict D, float *restrict G, float *restrict g, const int w, int nb) {
    int q = 0;
    for (; q + 8 <= nb; q += 8) {
        const float *x = X + q * n, *d = D + q * w;
        for (int i = 0; i < n; i++) {
            float *r = G + i * w, a[H] __attribute__((aligned(64)));
            for (int j = 0; j < w; j++) a[j] = r[j];
            for (int e = 0; e < 8; e++) { const float xi = x[e * n + i], *de = d + e * w; for (int j = 0; j < w; j++) a[j] += xi * de[j]; }
            for (int j = 0; j < w; j++) r[j] = a[j];
        }
    }
    for (; q < nb; q++) for (int i = 0; i < n; i++) { const float xi = X[q * n + i]; for (int j = 0; j < w; j++) G[i * w + j] += xi * D[q * w + j]; }
    for (q = 0; q < nb; q++) for (int j = 0; j < w; j++) g[j] += D[q * w + j];
}
IN void relu(float *a, int n) { for (int j = 0; j < n; j++) a[j] = a[j] > 0 ? a[j] : 0; }
IN void gate(float *restrict a, const float *restrict act, int n) { for (int j = 0; j < n; j++) a[j] = act[j] > 0 ? a[j] : 0; }
IN void transpose(const float *restrict W, float *restrict T, int n, int m) { for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) T[j * n + i] = W[i * m + j]; }

typedef struct { int Wf, bf, Wp, bp, Wo, bo, Wd, bd, Wk, bk, Wr, br, n; } L;
static L layout(int F, int K, int res) {
    L l; int p = 0;
#define A(x, s) l.x = p; p += ((s) + 15) / 16 * 16;
    A(Wf, F * H) A(bf, H) A(Wp, H * H) A(bp, H) A(Wo, H) A(bo, 1) A(Wd, H * H) A(bd, H) A(Wk, H * KS) A(bk, KS)
    A(Wr, res ? K * F * H : 0) A(br, res ? K * H : 0)
    l.n = p; return l;
}
/* sessions of the windows: with them the mean error of every session in the batch is removed from the error (within-session loss); 0: squared error */
static const int *GRP = 0; static int NG = 0;
void set_groups(const int *g, int n) { GRP = g; NG = n; }

/* domain branch of a batch: weighted cross-entropy gradients into G; adds -lam * d loss / d f to gf */
static void domain(const L *l, const float *P, const float *Td, const float *Tk, float *G, const float *f, const int *t, int nk, float w, float lam, float *restrict gf) {
    static __thread M z, gz, g; static __thread float ob[B * KS] __attribute__((aligned(64)));
    mul(f, H, P + l->Wd, P + l->bd, z, H, B); relu(z, B * H);
    mul(z, H, P + l->Wk, P + l->bk, ob, KS, B);
    for (int q = 0; q < B; q++) {
        float m = -1e30f, s = 0, *o = ob + q * KS;
        for (int k = 0; k < nk; k++) if (o[k] > m) m = o[k];
        for (int k = 0; k < nk; k++) { o[k] = expf(o[k] - m); s += o[k]; }
        for (int k = 0; k < nk; k++) o[k] = w * (o[k] / s - (k == t[q]));
        for (int k = nk; k < KS; k++) o[k] = 0;
    }
    acc(z, H, ob, G + l->Wk, G + l->bk, KS, B);
    mul(ob, KS, Tk, 0, gz, H, B); gate(gz, z, B * H);
    acc(f, H, gz, G + l->Wd, G + l->bd, H, B);
    mul(gz, H, Td, 0, g, H, B); gate(g, f, B * H);
    for (int j = 0; j < B * H; j++) gf[j] -= lam * g[j];
}

int train(const float *X, int F, const float *y, const int *dom, int K, const int *tr, int n, const int *cal, const int *te, int nt, int kind,
          float lr, float lam, int epochs, const int *perm, const int *pick, const float *iWf, const float *iWp, const float *iWo, const float *iWd,
          const float *iWk, float *out) {
    if (K > KS) return 2;
    int res = kind == 2, one[B], zero[B], dq[B], ord[B]; L l = layout(F, K, res);
    float *P, *G, *M1, *M2, *E, *xb;
    size_t sz = l.n * sizeof(float);
    if (posix_memalign((void **)&P, 64, sz) || posix_memalign((void **)&G, 64, sz) || posix_memalign((void **)&M1, 64, sz) ||
        posix_memalign((void **)&M2, 64, sz) || posix_memalign((void **)&E, 64, (F * H + H) * 4) || posix_memalign((void **)&xb, 64, B * F * 4)) return 1;
    static __thread M f, u, gu, gf; static __thread float Tp[H * H], Td[H * H], Tk[KS * H];
    memset(P, 0, sz); memset(M1, 0, sz); memset(M2, 0, sz);
    memcpy(P + l.Wf, iWf, F * H * 4); memcpy(P + l.Wp, iWp, H * H * 4); memcpy(P + l.Wo, iWo, H * 4); memcpy(P + l.Wd, iWd, H * H * 4);
    for (int j = 0; j < H; j++) memcpy(P + l.Wk + j * KS, iWk + j * K, K * 4);
    for (int q = 0; q < B; q++) { one[q] = 1; zero[q] = 0; }
    long step = 0; double b1 = 1, b2 = 1;
    for (int ep = 0; ep < epochs; ep++) {
        const int *pm = perm + (size_t)ep * n, *pk = pick + (size_t)ep * n;
        for (int i0 = 0; i0 + B <= n; i0 += B) {
            memset(G, 0, sz);
            int start[KS + 1], c = 0;                       /* batch sorted by training subject */
            for (int k = 0; k < K; k++) { start[k] = c; for (int q = 0; q < B; q++) if (dom[tr[pm[i0 + q]]] == k) ord[c++] = tr[pm[i0 + q]]; }
            start[K] = B;
            for (int q = 0; q < B; q++) { memcpy(xb + q * F, X + (size_t)ord[q] * F, F * 4); dq[q] = dom[ord[q]]; }
            if (res) for (int k = 0; k < K; k++) {
                const float *wr = P + l.Wr + k * F * H, *br = P + l.br + k * H;
                for (int i = 0; i < F * H; i++) E[i] = P[l.Wf + i] + wr[i];
                for (int j = 0; j < H; j++) E[F * H + j] = P[l.bf + j] + br[j];
                mul(xb + start[k] * F, F, E, E + F * H, f + start[k] * H, H, start[k + 1] - start[k]);
            } else mul(xb, F, P + l.Wf, P + l.bf, f, H, B);
            relu(f, B * H);
            mul(f, H, P + l.Wp, P + l.bp, u, H, B); relu(u, B * H);
            float ou[B];
            for (int q = 0; q < B; q++) {
                float s = P[l.bo], *wo = P + l.Wo, *go = G + l.Wo;
                for (int j = 0; j < H; j++) s += u[q * H + j] * wo[j];
                float o = 1.f / (1.f + expf(-s)), g;
                if (GRP) { ou[q] = o; continue; }
                g = 2.f * (o - y[ord[q]]) / B * o * (1 - o);
                G[l.bo] += g;
                for (int j = 0; j < H; j++) { go[j] += g * u[q * H + j]; gu[q * H + j] = u[q * H + j] > 0 ? g * wo[j] : 0; }
            }
            if (GRP) {
                float mean[NG], cnt[NG], *wo = P + l.Wo, *go = G + l.Wo;
                for (int k = 0; k < NG; k++) mean[k] = cnt[k] = 0;
                for (int q = 0; q < B; q++) { mean[GRP[ord[q]]] += ou[q] - y[ord[q]]; cnt[GRP[ord[q]]] += 1; }
                for (int q = 0; q < B; q++) {
                    const int k = GRP[ord[q]]; const float o = ou[q], g = 2.f * (o - y[ord[q]] - mean[k] / cnt[k]) / B * o * (1 - o);
                    G[l.bo] += g;
                    for (int j = 0; j < H; j++) { go[j] += g * u[q * H + j]; gu[q * H + j] = u[q * H + j] > 0 ? g * wo[j] : 0; }
                }
            }
            acc(f, H, gu, G + l.Wp, G + l.bp, H, B);
            transpose(P + l.Wp, Tp, H, H);
            mul(gu, H, Tp, 0, gf, H, B); gate(gf, f, B * H);
            if (kind) { transpose(P + l.Wd, Td, H, H); transpose(P + l.Wk, Tk, H, KS); }
            if (kind == 1 || kind == 2) domain(&l, P, Td, Tk, G, f, dq, K, 1.f / B, lam, gf);
            if (kind == 3) domain(&l, P, Td, Tk, G, f, zero, 2, .5f / B, lam, gf);
            if (res) for (int k = 0; k < K; k++) {
                float *gr = G + l.Wr + k * F * H, *hr = G + l.br + k * H;
                acc(xb + start[k] * F, F, gf + start[k] * H, gr, hr, H, start[k + 1] - start[k]);
                for (int i = 0; i < F * H; i++) G[l.Wf + i] += gr[i];
                for (int j = 0; j < H; j++) G[l.bf + j] += hr[j];
            } else acc(xb, F, gf, G + l.Wf, G + l.bf, H, B);
            if (kind == 3) {
                for (int q = 0; q < B; q++) memcpy(xb + q * F, X + (size_t)cal[pk[i0 + q]] * F, F * 4);
                mul(xb, F, P + l.Wf, P + l.bf, f, H, B); relu(f, B * H); memset(gf, 0, sizeof(M));
                domain(&l, P, Td, Tk, G, f, one, 2, .5f / B, lam, gf);
                acc(xb, F, gf, G + l.Wf, G + l.bf, H, B);
            }
            step++; b1 *= .9; b2 *= .999;
            float c1 = lr / (1 - b1), c2 = 1 / sqrt(1 - b2);
            for (int i = 0; i < l.n; i++) {
                M1[i] = .9f * M1[i] + .1f * G[i]; M2[i] = .999f * M2[i] + .001f * G[i] * G[i];
                P[i] -= c1 * M1[i] / (sqrtf(M2[i]) * c2 + 1e-8f);
            }
        }
        for (int i = 0; i < nt; i++) {                      /* common weights only */
            float a[H], v[H], s = P[l.bo];
            mul(X + (size_t)te[i] * F, F, P + l.Wf, P + l.bf, a, H, 1); relu(a, H); mul(a, H, P + l.Wp, P + l.bp, v, H, 1); relu(v, H);
            for (int j = 0; j < H; j++) s += v[j] * P[l.Wo + j];
            out[(size_t)ep * nt + i] = 1.f / (1.f + expf(-s));
        }
    }
    free(P); free(G); free(M1); free(M2); free(E); free(xb); return 0;
}
