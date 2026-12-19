"""kripto_mum3.py — mum2 iyi: bağlamla sınavda fark +6..+9 (iç mum aşağı kırılım T4+H+S, yutan ayı H+S+D…), ort ~−%0.01..−0.03 (limit).
Ekler: (1) 4. parça: E1 = 1 saatlik grafikte aşağı trend (15dk EMA200 ~ 50 saat; burada 1s EMA50<EMA200 ≈ 15dk EMA200<EMA800), BG = BTC 4 saatte düşüş;
(2) hedef/stop ızgarası (%0.7/%1, %1/%0.7, %1/%1, %1.5/%1, %0.5/%0.5) · (3) GERİ SIÇRAMA GİRİŞİ: mum kapanışından sonra 15 dk içinde fiyat +%0.3 sıçrarsa oradan SAT (limit), yoksa atla.
Önceki: kripto_mum2.py ←  — 🕯️ MUM + YER/BAĞLAM (2026-12-19). mum_rapor: formasyonlar tek başına yön vermiyor; tutarlı olan sadece SAT tarafı
(15 dk üç kara karga, iç mum aşağı kırılım; yutan ayı) — küçük ama iki dönemde de doğru yön. Şimdi bağlam parçaları ekle.
Veri: 1 dk → 15 dk mum, 150 coin, 2026-06..11. Öğren: ilk 4 ay · Sına: son 2 ay. Hedef ±%1 / 60 dk (giriş 1 dk sonra).
Parçalar: T4) 4 saatlik getiri < −%1 · T15) 15dk EMA50 < EMA200 (aşağı trend) · B) BTC 1 saat < 0 · H) mum hacmi ≥ 1.5× ort ·
S) mumda satıcı baskın (alıcı payı < 0.45) · D) günün dibine yakın (konum ≤ 0.25) · U) günün tepesine yakın (konum ≥ 0.75; dirençten dönüş).
Her taban × parça tek/ikili/üçlü birleşimler; ÖĞRENME'de en iyi 10 birleşim seçilir, SINAV sonucu raporlanır (dürüst)."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import numpy as np
import pandas as pd
import kripto_motor as M
import kripto_hizli_ml as HM

DK = 60_000; P = 15


def main():
    D = M.yukle(); N = D["N"]; q = np.nanmean(D["Q24"][:, N - 24 * 180:], axis=1); q[0] = np.inf
    adlar = [D["kodlar"][int(r)] for r in np.argsort(-np.nan_to_num(q, nan=-1))[:151]]; del D
    with ThreadPoolExecutor(16) as ex:
        A = list(ex.map(HM.indir, adlar))
    ok = [(a, x) for a, x in zip(adlar, A) if x is not None]; del A
    t0 = min(x[0, 0] for _, x in ok); t0 -= t0 % (15 * DK); t1 = max(x[-1, 0] for _, x in ok); n = int((t1 - t0) // DK) + 1; n -= n % 15
    nc = len(ok); C = np.full((nc, n), np.nan, np.float32); Hh = C.copy(); L = C.copy(); Q = np.zeros((nc, n), np.float32); TB = Q.copy()
    for k, (_, x) in enumerate(ok):
        i = ((x[:, 0] - t0) // DK).astype(int); v = (i >= 0) & (i < n); i = i[v]; x = x[v]
        Hh[k, i] = x[:, 1]; L[k, i] = x[:, 2]; C[k, i] = x[:, 3]; Q[k, i] = x[:, 4]; TB[k, i] = x[:, 5]
    bi = [a for a, _ in ok].index("BTCUSDT"); del ok
    C = pd.DataFrame(C.T).ffill(limit=5).to_numpy(np.float32).T
    Hh = np.where(np.isnan(Hh), C, Hh); L = np.where(np.isnan(L), C, L)
    nb = n // P
    O_ = C[:, np.arange(nb) * P - 1].copy(); O_[:, 0] = C[:, 0]
    Cb = C[:, np.arange(nb) * P + P - 1]; Hb = np.nanmax(Hh.reshape(nc, nb, P), 2); Lb = np.nanmin(L.reshape(nc, nb, P), 2)
    Qb = Q.reshape(nc, nb, P).sum(2); TBb = TB.reshape(nc, nb, P).sum(2)
    p = lambda X, k=1: np.roll(X, k, axis=1)
    ew = lambda X, s: pd.DataFrame(X.T).ewm(span=s, adjust=False, min_periods=s).mean().to_numpy().T
    with np.errstate(invalid="ignore", divide="ignore"):
        rng_ = Hb - Lb; govde = np.abs(Cb - O_); yesil = Cb >= O_
        atr = pd.DataFrame(rng_.T).rolling(48, min_periods=20).mean().to_numpy().T
        qort = pd.DataFrame(Qb.T).rolling(96, min_periods=40).mean().to_numpy().T
        H1d = pd.DataFrame(Hb.T).rolling(96, min_periods=60).max().to_numpy().T; L1d = pd.DataFrame(Lb.T).rolling(96, min_periods=60).min().to_numpy().T
        kon = (Cb - L1d) / (H1d - L1d + 1e-12)
        e50, e200 = ew(Cb, 50), ew(Cb, 200)
        r4 = Cb / p(Cb, 16) - 1; b1 = np.broadcast_to((Cb[bi] / p(Cb, 4)[bi] - 1)[None, :], Cb.shape)
        pay = TBb / (Qb + 1e-9)
        TAB = {"üç kara karga": (~yesil) & (~p(yesil)) & (~p(yesil, 2)) & (Cb < p(Cb)) & (p(Cb) < p(Cb, 2)) & (govde > 0.5 * atr),
               "iç mum aşağı kırılım": (p(Hb) < p(Hb, 2)) & (p(Lb) > p(Lb, 2)) & (Cb < p(Lb, 2)),
               "yutan ayı": p(yesil) & (~yesil) & (Cb <= p(O_)) & (O_ >= p(Cb)) & (govde > p(govde))}
        e800 = ew(Cb, 800); b4 = np.broadcast_to((Cb[bi] / p(Cb, 16)[bi] - 1)[None, :], Cb.shape)
        PAR = {"E1": e200 < e800, "BG": b4 < -0.005, "T4": r4 < -0.01, "T15": e50 < e200, "B": b1 < 0, "H": Qb >= 1.5 * qort, "S": pay < 0.45, "D": kon <= 0.25, "U": kon >= 0.75}
    gec = np.isfinite(Cb) & np.isfinite(atr) & np.isfinite(e200); gec[:, :810] = False; gec[:, nb - 6:] = False; gec[bi] = False
    rr, bb = np.nonzero(gec); ii = bb * P + P - 1
    import numba

    @numba.njit
    def oyna(C, Hh, L, rr, ii, tp, sl, sicrama, h):
        out = np.full(len(rr), np.nan)
        for k in range(len(rr)):
            r = rr[k]; j = ii[k] + 1; e = C[r, j]
            if not np.isfinite(e): continue
            if sicrama > 0:          # 15 dk içinde +sicrama'ya limit SAT
                hedefg = e * (1 + sicrama); g = -1
                for m in range(j + 1, j + 16):
                    if Hh[r, m] >= hedefg: g = m; break
                if g < 0: continue
                e = hedefg; j = g
            res = np.nan
            for m in range(j + 1, j + h + 1):
                if Hh[r, m] >= e * (1 + sl): res = -sl; break
                if L[r, m] <= e * (1 - tp): res = tp; break
            if np.isnan(res): res = 1 - C[r, j + h] / e
            out[k] = res
        return out
    ogr = ii < n * 4 // 6; gun_s = (n - n * 4 // 6) / 1440
    al, sat = HM.etiket(C, Hh, L, ii, rr); up = al >= 0.0099; dn = al <= -0.0099
    out = ["# 🕯️ Mum + bağlam 3 — 15 dk SAT, öğren 4 ay → sına 2 ay; 4. parça + hedef/stop + geri sıçrama girişi", "",
           "E1=1 saatlik aşağı trend · BG=BTC 4s düşüş · T4=coin 4s düşüş · T15=15dk aşağı trend · B=BTC 1s düşüş · H=yüksek hacim · S=satıcı baskın · D=günün dibi · U=günün tepesi", "",
           "| taban | parçalar | ÖĞR fark | SINAV günde | giriş | hedef/stop | SINAV kârlı % | ort % limit | ort % market |", "|---|---|---|---|---|---|---|---|---|"]
    for tad, T in TAB.items():
        tm = T[rr, bb]; sonuc = []
        for k in (2, 3, 4):
            for kom in combinations(PAR, k):
                m = tm.copy()
                for c in kom: m &= PAR[c][rr, bb]
                o_ = m & ogr
                if o_.sum() < 300: continue
                sonuc.append((dn[o_].mean() - up[o_].mean(), kom, m))
        sonuc.sort(key=lambda x: -x[0])
        for fo, kom, m in sonuc[:4]:
            s_ = m & ~ogr
            if s_.sum() < 30: continue
            r2, i2 = rr[s_].astype(np.int64), ii[s_].astype(np.int64)
            for gad, sic in (("hemen", 0.0), ("+%0.3 sıçramada", 0.003)):
                for tp, sl in ((0.01, 0.01), (0.007, 0.01), (0.01, 0.007), (0.015, 0.01), (0.005, 0.005)):
                    g = oyna(C, Hh, L, r2, i2, tp, sl, sic, 60); v = np.isfinite(g); g = g[v]
                    if len(g) < 20: continue
                    mal = (0.0004, 0.002) if sic else (0.001, 0.003)
                    out.append(f"| {tad} | {'+'.join(kom)} | {fo*100:+.1f} | {len(g) / gun_s:.0f} | {gad} | %{tp*100:.1f}/%{sl*100:.1f} | {(g > 0).mean()*100:.0f} | {(g - mal[0]).mean()*100:+.2f} | {(g - mal[1]).mean()*100:+.2f} |")
        M._log(tad)
    M.yaz("mum3_rapor.md", out)


if __name__ == "__main__":
    main()
