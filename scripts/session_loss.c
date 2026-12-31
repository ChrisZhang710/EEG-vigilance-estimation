/* The MLP of domain_generalization.c with a squared error from which the mean error of every session (within the batch) is removed, so that
   the training no longer rewards the level of a session.  centred = 0 gives the original loss.  Compiled by scripts/jne_checks.py. */
#include "domain_generalization.c"

int train_session(const float *X, int F, const float *y, const int *grp, int n_grp, const int *tr, int n, const int *te, int nt, int centred, float lr, int epochs,
                  const int *perm, const float *iWf, const float *iWp, const float *iWo, float *out) {
    L l = layout(F, 1, 0);
    float *P, *G, *M1, *M2, *xb, *mean = malloc(n_grp * 4), *cnt = malloc(n_grp * 4);
    size_t sz = l.n * sizeof(float);
    if (posix_memalign((void **)&P, 64, sz) || posix_memalign((void **)&G, 64, sz) || posix_memalign((void **)&M1, 64, sz) || posix_memalign((void **)&M2, 64, sz) ||
        posix_memalign((void **)&xb, 64, B * F * 4)) return 1;
    static __thread M f, u, gu, gf; static __thread float Tp[H * H];
    memset(P, 0, sz); memset(M1, 0, sz); memset(M2, 0, sz);
    memcpy(P + l.Wf, iWf, F * H * 4); memcpy(P + l.Wp, iWp, H * H * 4); memcpy(P + l.Wo, iWo, H * 4);
    double b1 = 1, b2 = 1;
    for (int ep = 0; ep < epochs; ep++) {
        const int *pm = perm + (size_t)ep * n;
        for (int i0 = 0; i0 + B <= n; i0 += B) {
            memset(G, 0, sz);
            for (int q = 0; q < B; q++) memcpy(xb + q * F, X + (size_t)tr[pm[i0 + q]] * F, F * 4);
            mul(xb, F, P + l.Wf, P + l.bf, f, H, B); relu(f, B * H);
            mul(f, H, P + l.Wp, P + l.bp, u, H, B); relu(u, B * H);
            float o[B], e[B];
            memset(mean, 0, n_grp * 4); memset(cnt, 0, n_grp * 4);
            for (int q = 0; q < B; q++) {
                float s = P[l.bo]; int i = tr[pm[i0 + q]];
                for (int j = 0; j < H; j++) s += u[q * H + j] * P[l.Wo + j];
                o[q] = 1.f / (1.f + expf(-s)); e[q] = o[q] - y[i];
                mean[grp[i]] += e[q]; cnt[grp[i]] += 1;
            }
            for (int q = 0; q < B; q++) {
                int i = tr[pm[i0 + q]];
                float g = 2.f * (e[q] - (centred ? mean[grp[i]] / cnt[grp[i]] : 0)) / B * o[q] * (1 - o[q]);
                G[l.bo] += g;
                for (int j = 0; j < H; j++) { G[l.Wo + j] += g * u[q * H + j]; gu[q * H + j] = u[q * H + j] > 0 ? g * P[l.Wo + j] : 0; }
            }
            acc(f, H, gu, G + l.Wp, G + l.bp, H, B);
            transpose(P + l.Wp, Tp, H, H);
            mul(gu, H, Tp, 0, gf, H, B); gate(gf, f, B * H);
            acc(xb, F, gf, G + l.Wf, G + l.bf, H, B);
            b1 *= .9; b2 *= .999;
            float c1 = lr / (1 - b1), c2 = 1 / sqrt(1 - b2);
            for (int i = 0; i < l.n; i++) {
                M1[i] = .9f * M1[i] + .1f * G[i]; M2[i] = .999f * M2[i] + .001f * G[i] * G[i];
                P[i] -= c1 * M1[i] / (sqrtf(M2[i]) * c2 + 1e-8f);
            }
        }
        for (int i = 0; i < nt; i++) {
            float a[H], v[H], s = P[l.bo];
            mul(X + (size_t)te[i] * F, F, P + l.Wf, P + l.bf, a, H, 1); relu(a, H); mul(a, H, P + l.Wp, P + l.bp, v, H, 1); relu(v, H);
            for (int j = 0; j < H; j++) s += v[j] * P[l.Wo + j];
            out[(size_t)ep * nt + i] = 1.f / (1.f + expf(-s));
        }
    }
    free(P); free(G); free(M1); free(M2); free(xb); free(mean); free(cnt); return 0;
}
