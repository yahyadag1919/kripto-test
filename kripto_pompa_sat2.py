"""kripto_pompa_sat2.py — 🔥 pompa → SAT, DOĞRULAMA (2026-12-25). pompa_sat_rapor: tek başına iki dönemde de artı olan parça = HACİM ŞOKU
(o saatin hacmi önceki 24 saat ortalamasının ≥25 katı): 10'da 9.3 kârlı, +%0.08. İkili parçalar +0.2..+0.5 ama ~200 denemeden seçildi (şişik olabilir).
Burada: ilk testte HİÇ kullanılmamış olaylar (ilk testin örneklemi aynı tohumla yeniden üretilip çıkarılır), hacim şoku eşikleri 15/25/40/60
ve ilk testin en iyi ikilileri, 1 dk."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import kripto_motor as M
from kripto_pompa_sat import dakika_g, oyna


def main():
    D = M.yukle(); N = D["N"]
    t24 = int((np.datetime64("2024-01-01", "ms").astype(np.int64) - D["t0"]) // M.SAAT)
    t26 = int((np.datetime64("2026-01-01", "ms").astype(np.int64) - D["t0"]) // M.SAAT)
    g1, g4, g24 = M.getiri(D, 1), M.getiri(D, 4), M.getiri(D, 24)
    QV = np.nan_to_num(D["QV"]).astype(np.float32); q24 = M.kayan(D, QV, 24, "mean")
    with np.errstate(all="ignore"):
        hsok = QV / np.roll(q24, 1, axis=1)
    hmax24 = M.kayan(D, D["HF"], 24, "max")
    with np.errstate(all="ignore"):
        tepeden = D["CF"] / hmax24 - 1
    Q24 = D["Q24"]; F0 = D["F0"]
    m0 = ((g1 >= 0.20) | (g4 >= 0.25) | (g24 >= 0.50) | ((hsok >= 20) & (g1 >= 0.05))) & D["var"] & (Q24 >= 1e6)
    m0[:, :t24] = False; m0[:, N - 30:] = False
    r0, i0 = M.tekil(D, *np.nonzero(m0), 6)
    gun = (i0.max() - i0.min()) / 24
    k = np.arange(len(r0))
    if len(k) > 2400: k = np.sort(np.random.default_rng(5).choice(len(k), 2400, replace=False))
    er, ei = r0[k], i0[k]
    eski = pd.DataFrame(dict(g1=g1[er, ei], g4=g4[er, ei], tepeden=tepeden[er, ei], fund=F0[er, ei]))
    gor = set(zip(er.tolist(), ei.tolist()))
    tut = hsok[r0, i0] >= 15; rs, is_ = r0[tut], i0[tut]
    yeni = np.array([(int(r), int(i)) not in gor for r, i in zip(rs, is_)])
    q = {o: np.nanquantile(eski[o], [1 / 3, 2 / 3]) for o in ("g1", "g4", "tepeden", "fund")}
    X = pd.DataFrame(dict(r=rs, i=is_, hsok=hsok[rs, is_], g1=g1[rs, is_], g4=g4[rs, is_], tepeden=tepeden[rs, is_], fund=F0[rs, is_], yeni=yeni))
    gun_say = {T: (X.hsok >= T).sum() / gun for T in (15, 25, 40, 60)}
    X = X[X.yeni].reset_index(drop=True)
    if len(X) > 2600: X = X.iloc[np.sort(np.random.default_rng(9).choice(len(X), 2600, replace=False))].reset_index(drop=True)
    ts = D["t0"] + (X.i.to_numpy() + 1) * M.SAAT
    with ThreadPoolExecutor(16) as ex:
        A = list(ex.map(lambda z: dakika_g(D["kodlar"][int(z[0])], int(z[1]), 1), zip(X.r, ts)))
    for sl, ad, hh in ((0.15, "s15", 6), (0.25, "s25", 6), (0.03, "z3", 1), (0.05, "z5", 1), (0.08, "z8", 1), (0.15, "z15", 1), (0.05, "y5", 2), (0.15, "y15", 2)):
        R = [oyna(a, int(t), 0.01, sl, hh) if a is not None else None for a, t in zip(A, ts)]
        X[ad] = [x[0] - 0.002 if x else np.nan for x in R]
        if ad == "s15": X["saat"] = [x[1] if x else np.nan for x in R]
    X = X.dropna(subset=["s15"]); X["d26"] = X.i >= t26
    out = ["# 🔥 Pompa → SAT doğrulama — ilk testte görülmemiş olaylar, 1 dk veri, +%1 hedef, 6 saat, %0.2 masraf", "",
           f"Yeni (görülmemiş) ölçülen olay: {len(X)}", "",
           "| seçim | günde ≈ | n | kârlı % | 1 saatte +%1 % | ort net % stop 15 | 2024-25 / 2026 | ort net % stop 25 |", "|---|---|---|---|---|---|---|---|"]

    def satir(ad, mm, gs):
        Z = X[mm]
        if len(Z) < 30: out.append(f"| {ad} | {gs:.1f} | az ({len(Z)}) | | | | | |"); return
        z = Z.s15; h1 = (z > 0.005) & (Z.saat <= 1)
        out.append(f"| {ad} | {gs:.1f} | {len(Z)} | {(z > 0).mean()*100:.0f} | {h1.mean()*100:.0f} | {z.mean()*100:+.2f} | "
                   f"{z[~Z.d26].mean()*100:+.2f} / {z[Z.d26].mean()*100:+.2f} | {Z.s25.mean()*100:+.2f} |")
    for T in (15, 25, 40, 60):
        satir(f"hacim şoku ≥{T}×", X.hsok >= T, gun_say[T])
    b = X.hsok >= 25; oran25 = gun_say[25] / max(1, b.sum())
    for ad, mm in (("≥25× + funding > orta (longlar ödüyor)", b & (X.fund > q["fund"][1])), ("≥25× + 4s yükseliş düşük", b & (X.g4 <= q["g4"][0])),
                   ("≥25× + tepeden orta geri çekilme", b & X.tepeden.between(q["tepeden"][0], q["tepeden"][1])),
                   ("≥25× + 1s yükseliş orta", b & X.g1.between(q["g1"][0], q["g1"][1]))):
        satir(ad, mm, oran25 * mm.sum())
    out += ["", "## ZAMAN STOPU — +%1'e ulaşmazsa 1 (veya 2) saatte çık (hacim şoku ≥25× ve ≥40×)", "",
            "| seçim | ayar | kârlı % | ort net % | 2024-25 / 2026 |", "|---|---|---|---|---|"]
    for ad, mm in (("≥25×", X.hsok >= 25), ("≥40×", X.hsok >= 40), ("≥25× + tepeden orta", b & X.tepeden.between(q["tepeden"][0], q["tepeden"][1]))):
        Z = X[mm]
        for kol, ac in (("z3", "stop %3 · 1 saat"), ("z5", "stop %5 · 1 saat"), ("z8", "stop %8 · 1 saat"), ("z15", "stop %15 · 1 saat"), ("y5", "stop %5 · 2 saat"), ("y15", "stop %15 · 2 saat"), ("s15", "stop %15 · 6 saat (eski)")):
            z = Z[kol].dropna()
            out.append(f"| {ad} | {ac} | {(z > 0).mean()*100:.0f} | {z.mean()*100:+.2f} | {z[~Z.d26].mean()*100:+.2f} / {z[Z.d26].mean()*100:+.2f} |")
    M.yaz("pompa_sat2_rapor.md", out)


if __name__ == "__main__":
    main()
