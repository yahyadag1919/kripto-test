"""kripto_pompa_sat.py — 🔥 AŞIRI POMPA → SAT ailesi, +%1 hızlı hedef, KORUMA PARÇALARI (2026-12-22).
olay_avi_rapor v2: pompa olaylarında +%1'e 10'da ~9 değiyor ama birkaç büyük zarar kârı siliyor. Burada aile birleşik (1s ≥+%20 · 4s ≥+%25 ·
24s ≥+%50 · hacim şoku ≥20× ve 1s ≥+%5), 2024 → bugün, ≤2400 olay 1 dk veriyle. Her olayda özellikler (BTC, funding, aynı anda pompalanan coin
sayısı, coin yaşı, likidite, 7 gün getirisi, tepeden geri dönüş, hacim şoku) → hangi parçalar kaybedenleri ayıklıyor? Tek ve ikili filtreler, iki dönem."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import itertools
import numpy as np
import pandas as pd
import kripto_motor as M

DK = 60_000


def dakika_g(sym, t, gun):
    g0 = datetime.fromtimestamp(t / 1000, timezone.utc).date()
    rows = []
    for d in range(gun + 1):
        rows += M._zip_satirlar(f"{M.ARSIV}/daily/klines/{sym}/1m/{sym}-1m-{(g0 + timedelta(days=d)).isoformat()}.zip") or []
    a = np.array([[float(r[0]), float(r[2]), float(r[3]), float(r[4]), float(r[7])] for r in rows if r and r[0][:1].isdigit() and len(r) > 7])
    return a[np.argsort(a[:, 0])] if len(a) > 1000 else None


def oyna(a, t, tp, sl, h):
    """SAT. dönüş: (getiri, saat, en kötü ters hareket)"""
    T, Hh, L, C = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    j = np.searchsorted(T, t - DK)
    if j >= len(T) - 10: return None
    e = C[j] * (1 - 0.001); son = min(np.searchsorted(T, T[j] + h * 3600_000), len(T) - 1)
    mx = 0.0
    for m in range(j + 1, son + 1):
        mx = max(mx, Hh[m] / e - 1)
        if Hh[m] >= e * (1 + sl): return -sl, (T[m] - T[j]) / 3600_000, mx
        if L[m] <= e * (1 - tp): return tp, (T[m] - T[j]) / 3600_000, mx
    return -(C[son] / e - 1), h, mx


def main():
    D = M.yukle(); N = D["N"]
    t24 = int((np.datetime64("2024-01-01", "ms").astype(np.int64) - D["t0"]) // M.SAAT)
    t26 = int((np.datetime64("2026-01-01", "ms").astype(np.int64) - D["t0"]) // M.SAAT)
    g1, g4, g24, g168 = M.getiri(D, 1), M.getiri(D, 4), M.getiri(D, 24), M.getiri(D, 168)
    b4, b24 = M.btc_getiri(D, 4), M.btc_getiri(D, 24)
    QV = np.nan_to_num(D["QV"]).astype(np.float32); q24 = M.kayan(D, QV, 24, "mean")
    with np.errstate(all="ignore"):
        hsok = QV / np.roll(q24, 1, axis=1)
    hmax24 = M.kayan(D, D["HF"], 24, "max")
    with np.errstate(all="ignore"):
        tepeden = D["CF"] / hmax24 - 1
    Q24 = D["Q24"]; F0 = D["F0"]
    ilk = np.argmax(D["var"], axis=1); yas = np.arange(N)[None, :] - ilk[:, None]
    m = ((g1 >= 0.20) | (g4 >= 0.25) | (g24 >= 0.50) | ((hsok >= 20) & (g1 >= 0.05))) & D["var"] & (Q24 >= 1e6)
    pomp_say = ((g4 >= 0.15) & D["var"] & (Q24 >= 1e6)).sum(0)
    m[:, :t24] = False; m[:, N - 30:] = False
    rs, is_ = np.nonzero(m); rs, is_ = M.tekil(D, rs, is_, 6)
    gun_top = (is_.max() - is_.min()) / 24
    rng = np.random.default_rng(5); k = np.arange(len(rs))
    if len(k) > 2400: k = np.sort(rng.choice(len(k), 2400, replace=False))
    rs, is_ = rs[k], is_[k]
    X = pd.DataFrame(dict(r=rs, i=is_, g1=g1[rs, is_], g4=g4[rs, is_], g24=g24[rs, is_], g168=g168[rs, is_], btc4=b4[is_], btc24=b24[is_],
                          fund=F0[rs, is_], hsok=hsok[rs, is_], tepeden=tepeden[rs, is_], q24=Q24[rs, is_], yas=yas[rs, is_] / 24, pomp=pomp_say[is_]))
    ts = D["t0"] + (is_ + 1) * M.SAAT
    with ThreadPoolExecutor(16) as ex:
        A = list(ex.map(lambda z: dakika_g(D["kodlar"][int(z[0])], int(z[1]), 1), zip(rs, ts)))
    for sl, h, ad in ((0.15, 6, "s15"), (0.08, 6, "s8"), (0.25, 6, "s25"), (0.15, 24, "s15h24")):
        R = [oyna(a, int(t), 0.01, sl, h) if a is not None else None for a, t in zip(A, ts)]
        X[ad] = [x[0] - 0.002 if x else np.nan for x in R]
        if ad == "s15": X["saat"] = [x[1] if x else np.nan for x in R]; X["mx"] = [x[2] if x else np.nan for x in R]
    X = X.dropna(subset=["s15"]).reset_index(drop=True); X["d26"] = X.i >= t26
    oran_gun = len(X) / max(1, len(k)) * len(k) / gun_top   # (yaklaşık) olay/gün = toplam olay / gün
    oran_gun = (len(rs) / max(1, len(k))) * 0 + len(np.nonzero(m)[0]) / gun_top
    out = ["# 🔥 Aşırı pompa → SAT ailesi, +%1 hedef — koruma parçaları (1 dk veri, 2024 → bugün)", "",
           f"Olay (6 saat tekrar yok): toplam ≈ günde {len(M.tekil(D, *np.nonzero(m), 6)[0]) / gun_top:.1f} · 1 dk ölçülen {len(X)}", "",
           "## Stop / süre seçimi (hepsi)", "| ayar | kârlı % | ort net % | 2024-25 / 2026 |", "|---|---|---|---|"]
    for ad, ac in (("s8", "stop %8 · 6 saat"), ("s15", "stop %15 · 6 saat"), ("s25", "stop %25 · 6 saat"), ("s15h24", "stop %15 · 24 saat")):
        z = X[ad]; out.append(f"| {ac} | {(z > 0).mean()*100:.0f} | {z.mean()*100:+.2f} | {z[~X.d26].mean()*100:+.2f} / {z[X.d26].mean()*100:+.2f} |")
    kay = X[X.s15 < 0]
    out += ["", f"## Kaybeden işlemler ({len(kay)}) neye benziyor? (ortanca, kaybeden / kazanan)", "| özellik | kaybeden | kazanan |", "|---|---|---|"]
    oz = ["g1", "g4", "g24", "g168", "btc4", "btc24", "fund", "hsok", "tepeden", "q24", "yas", "pomp"]
    for o in oz:
        out.append(f"| {o} | {kay[o].median():.4g} | {X[X.s15 > 0][o].median():.4g} |")
    # tek filtreler (tertil) + ikili
    kes = {o: np.nanquantile(X[o], [1 / 3, 2 / 3]) for o in oz}
    fl = {}
    for o in oz:
        a, b = kes[o]
        fl[f"{o} düşük (≤{a:.3g})"] = X[o] <= a; fl[f"{o} orta"] = (X[o] > a) & (X[o] <= b); fl[f"{o} yüksek (>{b:.3g})"] = X[o] > b
    def satir(ad, mm, kol="s15"):
        z = X.loc[mm, kol]; a_ = z[~X.d26[mm]]; b_ = z[X.d26[mm]]
        return (min(a_.mean() if len(a_) > 15 else -9, b_.mean() if len(b_) > 15 else -9),
                f"| {ad} | {mm.mean() * oran_g:.1f} | {len(z)} | {(z > 0).mean()*100:.0f} | {z.mean()*100:+.2f} | {a_.mean()*100:+.2f} / {b_.mean()*100:+.2f} |")
    oran_g = len(M.tekil(D, *np.nonzero(m), 6)[0]) / gun_top
    sat = [satir(a, mm) for a, mm in fl.items() if mm.sum() >= 60]
    out += ["", "## Tek parça (stop %15, 6 saat) — en iyi 15", "| parça | günde ≈ | n | kârlı % | ort net % | 2024-25 / 2026 |", "|---|---|---|---|---|---|"]
    out += [s for _, s in sorted(sat, key=lambda z: -z[0])[:15]]
    ik = []
    ad_l = list(fl)
    for x, y in itertools.combinations(ad_l, 2):
        if x.split()[0] == y.split()[0]: continue
        mm = fl[x] & fl[y]
        if mm.sum() >= 60: ik.append(satir(f"{x} + {y}", mm))
    out += ["", "## İki parça birlikte — en iyi 20 (iki dönemde de en kötüsüne göre sıralı)", "| parçalar | günde ≈ | n | kârlı % | ort net % | 2024-25 / 2026 |", "|---|---|---|---|---|---|"]
    out += [s for _, s in sorted(ik, key=lambda z: -z[0])[:20]]
    X.to_csv("test_sonuclari/pompa_sat_olaylar.csv", index=False)
    M.yaz("pompa_sat_rapor.md", out)


if __name__ == "__main__":
    main()
