"""kripto_hizli_ml.py — ⚡🧠 1 SAATLİK %1 MODELİ (2026-12-18). Kullanıcı: 1 saat içinde %1, günde 50-100 bildirim, yüksek güven.
Tek tek desenler rastgeleyle aynıydı (hizli/hizli2/hizli3) → parçaları BİRLİKTE okuyan model (LightGBM).
Veri: Binance vadeli 1 dk mum, 2026-06..11 (6 ay), hacimce en büyük 150 coin. Karar anı: her 15 dk.
Özellikler (sadece geçmiş): getiri 1/5/15/60/240/1440 dk · oynaklık 15/60 · hacim oranları · taker alım payı 5/60 · 60 dk & 1 gün tepe/dip uzaklığı ·
BTC 5/15/60 dk · saat · kesit sırası (o an bütün coinler içinde 60 dk getiri sırası) · ortalama piyasa 60 dk.
Etiket: giriş = karar + 1 dk kapanış; 60 dk içinde önce +%1 mi (KAZAN) önce −%1 mi / süre (yön ayrı: AL modeli, SAT modeli).
Dürüst sınav: aya göre ileriye doğru (eğit: önceki aylar → sına: sonraki ay), eşik = EĞİTİM tahminlerinin üst %x'i. Masraf: market %0.2 / limit %0.08."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import kripto_motor as M

AYLAR = ["2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11"]
DK = 60_000; ADIM = 15; H = 60; TP = 0.01; SL = 0.01


def indir(sym):
    rows = []
    for ay in AYLAR:
        rows += M._zip_satirlar(f"{M.ARSIV}/monthly/klines/{sym}/1m/{sym}-1m-{ay}.zip") or []
    a = np.array([[float(r[0]), float(r[2]), float(r[3]), float(r[4]), float(r[7]), float(r[10])] for r in rows if r and r[0][:1].isdigit() and len(r) > 10], np.float64)
    return a[np.argsort(a[:, 0])] if len(a) > 20000 else None


def etiket(C, Hh, L, ii, rr):
    import numba

    @numba.njit(cache=False)
    def f(C, Hh, L, rr, ii, h, tp, sl):
        n = len(rr); al = np.full(n, np.nan); sat = np.full(n, np.nan)
        for k in range(n):
            r = rr[k]; j = ii[k] + 1; e = C[r, j]
            if not np.isfinite(e): continue
            a_ = np.nan; s_ = np.nan
            for m in range(j + 1, j + h + 1):
                hi = Hh[r, m]; lo = L[r, m]
                if not np.isfinite(hi): continue
                if np.isnan(a_):
                    if lo <= e * (1 - sl): a_ = -sl
                    elif hi >= e * (1 + tp): a_ = tp
                if np.isnan(s_):
                    if hi >= e * (1 + sl): s_ = -sl
                    elif lo <= e * (1 - tp): s_ = tp
                if not np.isnan(a_) and not np.isnan(s_): break
            cl = C[r, j + h]
            if np.isnan(a_): a_ = cl / e - 1
            if np.isnan(s_): s_ = 1 - cl / e
            al[k] = a_; sat[k] = s_
        return al, sat
    return f(C, Hh, L, rr, ii, H, TP, SL)


def main():
    import lightgbm as lgb
    D = M.yukle(); N = D["N"]
    q = np.nanmean(D["Q24"][:, N - 24 * 180:], axis=1); q[0] = np.inf
    adlar = [D["kodlar"][int(r)] for r in np.argsort(-np.nan_to_num(q, nan=-1))[:151]]
    del D
    with ThreadPoolExecutor(16) as ex:
        A = list(ex.map(indir, adlar))
    ok = [(a, x) for a, x in zip(adlar, A) if x is not None]; del A
    t0 = min(x[0, 0] for _, x in ok); t1 = max(x[-1, 0] for _, x in ok); n = int((t1 - t0) // DK) + 1
    nc = len(ok); M._log(f"coin {nc}, dakika {n}")
    C = np.full((nc, n), np.nan, np.float32); Hh = C.copy(); L = C.copy(); Q = np.zeros((nc, n), np.float32); TB = Q.copy()
    for k, (_, x) in enumerate(ok):
        i = ((x[:, 0] - t0) // DK).astype(int); Hh[k, i] = x[:, 1]; L[k, i] = x[:, 2]; C[k, i] = x[:, 3]; Q[k, i] = x[:, 4]; TB[k, i] = x[:, 5]
    bi = [a for a, _ in ok].index("BTCUSDT"); del ok
    # boşlukları doldur (fiyat)
    C = pd.DataFrame(C.T).ffill(limit=5).to_numpy(np.float32).T
    noktalar = np.arange(1500, n - H - 3, ADIM)
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = np.log(C)
        def ret(k): return lc[:, noktalar] - lc[:, noktalar - k]
        F = {}
        for k in (1, 5, 15, 60, 240, 1440): F[f"r{k}"] = ret(k)
        d1 = np.diff(lc, axis=1, prepend=np.nan)
        cs = np.nancumsum(d1 ** 2, axis=1)
        for k in (15, 60): F[f"vol{k}"] = np.sqrt((cs[:, noktalar] - cs[:, noktalar - k]) / k)
        F["vol_oran"] = F["vol15"] / (F["vol60"] + 1e-9)
        cq = np.cumsum(Q, axis=1); ct = np.cumsum(TB, axis=1)
        for k in (5, 15, 60): F[f"q{k}"] = (cq[:, noktalar] - cq[:, noktalar - k]) / k / ((cq[:, noktalar] - cq[:, noktalar - 1440]) / 1440 + 1e-9)
        for k in (5, 60): F[f"pay{k}"] = (ct[:, noktalar] - ct[:, noktalar - k]) / (cq[:, noktalar] - cq[:, noktalar - k] + 1e-9)
        H60 = pd.DataFrame(Hh.T).rolling(60, min_periods=40).max().to_numpy(np.float32).T[:, noktalar]
        L60 = pd.DataFrame(L.T).rolling(60, min_periods=40).min().to_numpy(np.float32).T[:, noktalar]
        H1d = pd.DataFrame(Hh.T).rolling(1440, min_periods=1000).max().to_numpy(np.float32).T[:, noktalar]
        L1d = pd.DataFrame(L.T).rolling(1440, min_periods=1000).min().to_numpy(np.float32).T[:, noktalar]
        cn = C[:, noktalar]
        F["tepe60"] = cn / H60 - 1; F["dip60"] = cn / L60 - 1; F["tepe1g"] = cn / H1d - 1; F["dip1g"] = cn / L1d - 1
        F["yer1g"] = (cn - L1d) / (H1d - L1d + 1e-12)
        for k in (5, 15, 60): F[f"btc{k}"] = np.broadcast_to(F[f"r{k}"][bi], cn.shape)
        F["piyasa60"] = np.broadcast_to(np.nanmedian(F["r60"], axis=0), cn.shape)
        F["sira60"] = pd.DataFrame(F["r60"]).rank(axis=0, pct=True).to_numpy()
        F["sira15"] = pd.DataFrame(F["r15"]).rank(axis=0, pct=True).to_numpy()
        F["saat"] = np.broadcast_to(((t0 + noktalar * DK) // 3600000 % 24).astype(np.float32), cn.shape)
    ad_ = list(F)
    rr, kk = np.nonzero(np.isfinite(cn) & np.isfinite(F["r1440"]))
    rr = rr[rr != bi] if False else rr
    m_ = rr != bi; rr, kk = rr[m_], kk[m_]
    X = np.stack([F[a][rr, kk] for a in ad_], axis=1).astype(np.float32); del F, lc, d1, cs, cq, ct
    ii = noktalar[kk]
    al, sat = etiket(C, Hh, L, ii, rr)
    ay = pd.to_datetime(t0 + ii * DK, unit="ms").to_period("M").astype(str).to_numpy()
    M._log(f"satır {len(X)}")
    out = ["# ⚡🧠 1 saatlik %1 modeli — dürüst ay ay sınav (eğitilmediği ayda), 150 coin, karar her 15 dk", "",
           f"Satır: {len(X):,} · özellik: {len(ad_)} · hedef %1 / stop %1 / 60 dk · giriş 1 dk gecikmeli", "",
           "| yön | sınav ayı | seçim (eğitimin üst %) | günde sinyal | kârlı % | ort % (limit) | ort % (market) | aynı ay hepsi kârlı % |", "|---|---|---|---|---|---|---|---|"]
    ozet = {}
    for yon, yv in (("AL", al), ("SAT", sat)):
        y = (yv > 0.0099).astype(int)
        for k, test_ay in enumerate(AYLAR[2:]):
            eg = np.isin(ay, AYLAR[:2 + k]) & np.isfinite(yv); te = (ay == test_ay) & np.isfinite(yv)
            mdl = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=63, min_child_samples=500, subsample=0.7, subsample_freq=1,
                                     colsample_bytree=0.7, reg_lambda=5.0, verbose=-1)
            mdl.fit(X[eg], y[eg])
            pe = mdl.predict_proba(X[eg][::5])[:, 1]; pt = mdl.predict_proba(X[te])[:, 1]
            gun = len(np.unique(ii[te] // 1440))
            for ust in (0.02, 0.01, 0.005, 0.002):
                thr = np.quantile(pe, 1 - ust); s = pt >= thr
                g = yv[te][s]
                if s.sum() < 20: out.append(f"| {yon} | {test_ay} | %{ust*100:.1f} | az | | | | |"); continue
                # coin başı 60 dk tekrar yok
                r2, i2 = rr[te][s], ii[te][s]; o = np.lexsort((i2, r2)); keep = np.ones(len(o), bool); sr, si = -1, -10**9
                for q_, idx in enumerate(o):
                    if r2[idx] == sr and i2[idx] - si < 60: keep[q_] = False
                    else: sr, si = r2[idx], i2[idx]
                g = g[o][keep]
                out.append(f"| {yon} | {test_ay} | %{ust*100:.1f} | {len(g) / gun:.0f} | {(g > 0).mean()*100:.0f} | {(g - 0.0008).mean()*100:+.2f} | {(g - 0.002).mean()*100:+.2f} | {(yv[te] > 0).mean()*100:.0f} |")
                ozet.setdefault((yon, ust), []).append(g)
            M._log(f"{yon} {test_ay}")
    out += ["", "## Toplam (4 sınav ayı birlikte)", "| yön | seçim | günde | kârlı % | ort % limit | ort % market |", "|---|---|---|---|---|---|"]
    gun_t = len(np.unique(ii[np.isin(ay, AYLAR[2:])] // 1440))
    for (yon, ust), gs in ozet.items():
        g = np.concatenate(gs)
        out.append(f"| {yon} | üst %{ust*100:.1f} | {len(g) / gun_t:.0f} | {(g > 0).mean()*100:.0f} | {(g - 0.0008).mean()*100:+.2f} | {(g - 0.002).mean()*100:+.2f} |")
    imp = sorted(zip(mdl.feature_importances_, ad_), reverse=True)[:12]
    out += ["", "En önemli özellikler (son SAT modeli): " + ", ".join(f"{a}" for _, a in imp)]
    M.yaz("hizli_ml_rapor.md", out)


if __name__ == "__main__":
    main()
