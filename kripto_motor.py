"""
kripto_motor.py — STANDART TEST MOTORU (2026-12-11).

Her yeni fikir aynı sıkı kontrollerden geçsin diye tek modül:
  • VERİ: Binance VADELİ arşivi, 2020-01'den bugüne, BÜTÜN USDT perpetual'lar (borsadan kaldırılanlar DAHİL),
    saatlik O/H/L/C + hacim + quote hacim + AGRESİF ALIM hacmi (taker buy) + işlem sayısı + funding.
    Delist sonrası arşivin yazdığı sıfır hacimli sahte mumlar atılır. Önbellek: veri_uzun/ (ayda bir güncellenir).
  • SİMÜLASYON: hedef/stop/süre, iz süren stop, kendi çıkış koşulu; komisyon (taker %0.05 × 2) + gerçek funding
    + coinin hacmine göre SLİPAJ.
  • RAPOR: işlem/olay kârlı oranı, ortalama, yıllara göre, iki yarı, BTC rejimi, aynı anlarda bütün coinler (piyasa),
    1 saat geç giriş, eğitim/sınav ayrımı, şans testi (olay bazında), üst üste kayıp ihtimali.

Kullanım:
    import kripto_motor as M
    D = M.yukle()                      # sözlük: kodlar, t0, N, O,H,L,C,V,QV,TBQ,NT (R×N float32), var, FC, btc ...
    rs, is_ = M.tekil(D, rs, is_, 72)  # aynı coin 72 saat tekrar yok
    net = M.sim(D, rs, is_, yon=-1, tp=0.03, sl=0.10, h=48)
    satirlar = M.rapor(D, "Turtle SAT", rs, is_, yon=-1, tp=0.03, sl=0.10, h=48)
"""
import io
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import requests

ARSIV = "https://data.binance.vision/data/futures/um"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
KLASOR = os.environ.get("VERI_UZUN", "veri_uzun")
SAAT = 3600 * 1000
BASLANGIC = os.environ.get("MOTOR_BASLANGIC", "2020-01")
PARALEL = int(os.environ.get("MOTOR_PARALEL", "16"))
KOMISYON = 0.0005 * 2                      # taker giriş + çıkış
HARIC = ("BTCDOMUSDT", "DEFIUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT", "USDCUSDT", "BTCSTUSDT")
_bas = time.time()


def _log(m):
    print(f"[motor {time.strftime('%H:%M:%S')} +{(time.time() - _bas) / 60:.1f}dk] {m}", flush=True)


# ============================================================================ VERİ
def _s3_liste(prefix, desen):
    out, marker = [], ""
    for _ in range(200):
        try:
            r = requests.get(S3, params={"prefix": prefix, "delimiter": "/", "marker": marker}, timeout=30)
        except Exception as e:
            _log(f"S3 hata {prefix[-40:]}: {e}")
            time.sleep(3)
            continue
        p = re.findall(desen, r.text)
        out += p
        if "<IsTruncated>true</IsTruncated>" not in r.text:
            break
        nm = re.findall(r"<NextMarker>([^<]+)</NextMarker>", r.text)
        if nm:
            marker = nm[0]
        else:
            k = re.findall(r"<Key>([^<]+)</Key>", r.text) or re.findall(r"<Prefix>([^<]+)</Prefix>", r.text)
            if not k:
                break
            marker = k[-1]
    return out


def semboller():
    s = _s3_liste("data/futures/um/monthly/klines/", r"<Prefix>data/futures/um/monthly/klines/([^/<]+)/</Prefix>")
    s = sorted(x for x in set(s) if x.endswith("USDT") and "_" not in x and x not in HARIC and x.isascii())
    _log(f"arşivde {len(s)} USDT perpetual sembol (delist dahil)")
    return s


def _zip_satirlar(url):
    for deneme in range(4):
        try:
            r = requests.get(url, timeout=40)
            if r.status_code == 404:
                return []
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            z = zipfile.ZipFile(io.BytesIO(r.content))
            sat = z.read(z.namelist()[0]).decode("utf-8", "replace").splitlines()
            if sat and not sat[0][:1].isdigit():
                sat = sat[1:]
            return [x.split(",") for x in sat if x]
        except Exception as e:
            if deneme == 3:
                _log(f"vazgeçildi {url[-70:]}: {str(e)[:60]}")
            time.sleep(2 * (deneme + 1))
    return None          # (denetim) indirme başarısız ≠ dosya yok (404 → []); çağıran ayı 'bitti' saymaz


def _aylar(bas, bit):
    y, m = bas
    while (y, m) <= bit:
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def _sembol_indir(sym, t0, N, son_ay):
    """Bir sembolün saatlik verisi + funding → npz (artımlı: sadece eksik aylar)."""
    yol = os.path.join(KLASOR, "sem", f"{sym}.npz")
    eski = None
    if os.path.exists(yol):
        try:
            z = np.load(yol)
            if int(z["t0"]) == t0:
                eski = {k: z[k] for k in z.files}
        except Exception:
            eski = None
    alan = ("O", "H", "L", "C", "V", "QV", "TBQ", "NT")
    A = {k: np.full(N, np.nan, np.float32) for k in alan}
    FD = np.zeros(N, np.float32)          # o saatte ödenen funding
    FS = np.full(N, np.nan, np.float32)   # son funding oranı (8 saate normalize)
    bitmis = set()
    if eski is not None:
        n0 = min(N, len(eski["C"]))
        for k in alan:
            A[k][:n0] = eski[k][:n0]
        FD[:n0] = eski["FD"][:n0]; FS[:n0] = eski["FS"][:n0]
        bitmis = set(str(x) for x in eski.get("aylar", []))
    b = datetime.fromtimestamp(t0 / 1000, tz=timezone.utc)
    yeni = []
    for y, m in _aylar((b.year, b.month), son_ay):
        ay = f"{y}-{m:02d}"
        if ay in bitmis:
            continue
        _k = _zip_satirlar(f"{ARSIV}/monthly/klines/{sym}/1h/{sym}-1h-{ay}.zip")
        if _k is None:
            continue                                         # (denetim) başarısız ay sonra yeniden denensin
        for s in _k:
            try:
                i = (int(s[0]) - t0) // SAAT
                if 0 <= i < N and float(s[5]) > 0:          # sıfır hacimli (delist sonrası sahte) mum atılır
                    A["O"][i], A["H"][i], A["L"][i], A["C"][i] = float(s[1]), float(s[2]), float(s[3]), float(s[4])
                    A["V"][i], A["QV"][i], A["NT"][i], A["TBQ"][i] = float(s[5]), float(s[7]), float(s[8]), float(s[10])
            except (ValueError, IndexError):
                continue
        for s in (_zip_satirlar(f"{ARSIV}/monthly/fundingRate/{sym}/{sym}-fundingRate-{ay}.zip") or []):
            try:
                i = (int(s[0]) - t0) // SAAT
                if 0 <= i < N:
                    aralik = float(s[1] or 8)
                    FD[i] += float(s[2]); FS[i] = float(s[2]) * 8.0 / max(1.0, aralik)
            except (ValueError, IndexError):
                continue
        yeni.append(ay)
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    np.savez_compressed(yol, t0=t0, aylar=np.array(sorted(bitmis | set(yeni))), FD=FD, FS=FS, **A)
    return sym, A, FD, FS


def _gunluk_ek(sym, t0, N, A, FD, FS, gunler):
    """İçinde bulunulan ay için günlük arşiv dosyaları (aylık henüz yayınlanmadı)."""
    for g in gunler:
        for s in (_zip_satirlar(f"{ARSIV}/daily/klines/{sym}/1h/{sym}-1h-{g}.zip") or []):
            try:
                i = (int(s[0]) - t0) // SAAT
                if 0 <= i < N and float(s[5]) > 0:
                    A["O"][i], A["H"][i], A["L"][i], A["C"][i] = float(s[1]), float(s[2]), float(s[3]), float(s[4])
                    A["V"][i], A["QV"][i], A["NT"][i], A["TBQ"][i] = float(s[5]), float(s[7]), float(s[8]), float(s[10])
            except (ValueError, IndexError):
                continue


def yukle(baslangic=BASLANGIC, gunluk_ek=False):
    """Bütün veriyi R×N dizilere toplar. Satır 0 = BTCUSDT."""
    yb, mb = map(int, baslangic.split("-"))
    t0 = int(datetime(yb, mb, 1, tzinfo=timezone.utc).timestamp() * 1000)
    simdi = datetime.now(timezone.utc)
    son_ay = (simdi.year, simdi.month - 1) if simdi.month > 1 else (simdi.year - 1, 12)
    bit = int(datetime(simdi.year, simdi.month, 1, tzinfo=timezone.utc).timestamp() * 1000)
    if gunluk_ek:
        bit = int(simdi.timestamp() * 1000) // SAAT * SAAT
    N = (bit - t0) // SAAT
    s = semboller()
    s = ["BTCUSDT"] + [x for x in s if x != "BTCUSDT"]
    _log(f"{len(s)} sembol indiriliyor ({baslangic} → {son_ay[0]}-{son_ay[1]:02d}), {PARALEL} paralel")
    sonuc = {}
    gunler = []
    if gunluk_ek:
        gunler = [f"{simdi.year}-{simdi.month:02d}-{d:02d}" for d in range(1, simdi.day)]
    with ThreadPoolExecutor(PARALEL) as ex:
        for n_, (sym, A, FD, FS) in enumerate(ex.map(lambda x: _sembol_indir(x, t0, N, son_ay), s)):
            if gunler:
                _gunluk_ek(sym, t0, N, A, FD, FS, gunler)
            if np.isfinite(A["C"]).sum() >= 24 * 30:
                sonuc[sym] = (A, FD, FS)
            if n_ % 50 == 0:
                _log(f"{n_}/{len(s)} sembol")
    kodlar = [x for x in s if x in sonuc]
    D = {"kodlar": kodlar, "t0": t0, "N": N}
    for k in ("O", "H", "L", "C", "V", "QV", "TBQ", "NT"):
        D[k] = np.stack([sonuc[x][0][k] for x in kodlar])
    D["FD"] = np.stack([sonuc[x][1] for x in kodlar]); D["FS"] = np.stack([sonuc[x][2] for x in kodlar])
    _log(f"{len(kodlar)} coin × {N} saat hazır")
    return _hazirla(D)


def _ffill(a):
    """R×N: NaN'ları satır boyunca ileri doldur."""
    idx = np.where(np.isfinite(a), np.arange(a.shape[1])[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    return a[np.arange(a.shape[0])[:, None], idx]


def _hazirla(D):
    C = D["C"]
    D["var"] = np.isfinite(C) & (C > 0)
    D["CF"] = _ffill(C).astype(np.float32)
    D["HF"] = np.where(D["var"], D["H"], D["CF"]).astype(np.float32)
    D["LF"] = np.where(D["var"], D["L"], D["CF"]).astype(np.float32)
    R, N = C.shape
    FC = np.zeros((R, N + 2), np.float64)
    FC[:, 1:N + 1] = np.cumsum(np.nan_to_num(D["FD"]).astype(np.float64), axis=1)
    FC[:, N + 1] = FC[:, N]
    D["FC"] = FC
    D["F0"] = _ffill(D["FS"]).astype(np.float32)           # son bilinen funding oranı (8 saatlik)
    D["btc"] = D["CF"][0].astype(np.float64)
    D["saat"] = ((D["t0"] // SAAT) + np.arange(N) + 1) % 24          # i. mum KAPANDIĞINDA UTC saat
    D["ilk"] = np.array([np.argmax(D["var"][r]) if D["var"][r].any() else N for r in range(R)])
    D["son"] = np.array([N - 1 - np.argmax(D["var"][r][::-1]) if D["var"][r].any() else -1 for r in range(R)])
    # 24 saatlik quote hacim (slipaj için)
    q = np.nan_to_num(D["QV"]).astype(np.float64)
    cs = np.cumsum(q, axis=1); q24 = cs.copy(); q24[:, 24:] = cs[:, 24:] - cs[:, :-24]
    D["Q24"] = q24.astype(np.float32)
    _log(f"hazır: {R} coin, {N} saat ({N / 24 / 365:.1f} yıl), delist edilmiş: {(D['son'] < N - 24 * 30).sum()}")
    return D


# ============================================================================ YARDIMCI GÖSTERGELER
def getiri(D, h):
    CF = D["CF"]; out = np.full(CF.shape, np.nan, np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:, h:] = CF[:, h:] / CF[:, :-h] - 1
    return out


def btc_getiri(D, h):
    b = D["btc"]; out = np.full(len(b), np.nan)
    out[h:] = b[h:] / b[:-h] - 1
    return out


def kayan(D, a, n, fn="mean", min_oran=0.8):
    import pandas as pd
    r = pd.DataFrame(a.T).rolling(n, min_periods=max(1, int(n * min_oran)))
    return getattr(r, fn)().to_numpy().T.astype(np.float32)


def gunluk_aralik(D):
    """Son 7 günün ortalama günlük aralığı ((24s en yüksek − en düşük) / fiyat)."""
    hm = kayan(D, D["HF"], 24, "max"); lm = kayan(D, D["LF"], 24, "min")
    with np.errstate(invalid="ignore", divide="ignore"):
        a24 = (hm - lm) / D["CF"]
    out = np.zeros(a24.shape, np.float32)
    for k in range(7):
        sh = 24 * k
        p = np.full(a24.shape, np.nan, np.float32)
        p[:, sh:] = a24[:, :a24.shape[1] - sh] if sh else a24
        out += p
    return out / 7


# ============================================================================ SİMÜLASYON
def kayma(D, rs, is_):
    """Coinin son 24s hacmine göre tek yön slipaj (oran)."""
    q = D["Q24"][rs, is_]
    return np.select([q >= 50e6, q >= 5e6, q >= 1e6], [0.0002, 0.0005, 0.001], 0.0025).astype(np.float64)


def sim(D, rs, is_, yon, tp=None, sl=0.15, h=72, iz=None, cikis=None, slipaj=True, parca=40000):
    """Giriş: i. mumun kapanışı. tp/sl: oran veya dizi. iz: iz süren stop oranı (tepeden). cikis: R×N bool (o mum
    kapanışında çık). Dönüş: net getiri (komisyon + funding + slipaj düşülmüş)."""
    rs = np.asarray(rs); is_ = np.asarray(is_)
    out = np.empty(len(rs))
    CF, HF, LF, FC, N = D["CF"], D["HF"], D["LF"], D["FC"], D["N"]
    for a in range(0, len(rs), parca):
        r_, i_ = rs[a:a + parca], is_[a:a + parca]
        n = len(r_)
        tp_ = np.full(n, np.inf) if tp is None else (np.full(n, float(tp)) if np.ndim(tp) == 0 else np.asarray(tp, float)[a:a + parca])
        sl_ = np.full(n, float(sl)) if np.ndim(sl) == 0 else np.asarray(sl, float)[a:a + parca]
        e = CF[r_, i_].astype(np.float64)
        acik = np.ones(n, bool); sonuc = np.full(n, np.nan); jc = np.full(n, h)
        tepe = e.copy()
        for t in range(1, h + 1):
            j = np.minimum(i_ + t, N - 1)
            lo, hi = LF[r_, j].astype(np.float64), HF[r_, j].astype(np.float64)
            if yon == 1:
                sev = e * (1 - sl_)
                if iz is not None:
                    sev = np.maximum(sev, tepe * (1 - iz))
                st = acik & (lo <= sev); hd = acik & ~st & (hi >= e * (1 + tp_))
                sonuc[st] = sev[st] / e[st] - 1; sonuc[hd] = tp_[hd]
            else:
                sev = e * (1 + sl_)
                if iz is not None:
                    sev = np.minimum(sev, tepe * (1 + iz))
                st = acik & (hi >= sev); hd = acik & ~st & (lo <= e * (1 - tp_))
                sonuc[st] = -(sev[st] / e[st] - 1); sonuc[hd] = tp_[hd]
            jc[st | hd] = t; acik &= ~(st | hd)
            if cikis is not None:
                xx = acik & cikis[r_, j]
                sonuc[xx] = yon * (CF[r_[xx], j[xx]] / e[xx] - 1); jc[xx] = t; acik &= ~xx
            if iz is not None:
                tepe = np.where(acik, np.maximum(tepe, hi) if yon == 1 else np.minimum(tepe, lo), tepe)
            if not acik.any():
                break
        son_ = np.minimum(i_[acik] + h, N - 1)
        sonuc[acik] = yon * (CF[r_[acik], son_] / e[acik] - 1)
        fund = FC[r_, np.minimum(i_ + 1 + jc, N + 1)] - FC[r_, np.minimum(i_ + 2, N + 1)]   # (denetim) giriş anındaki ödeme hariç
        kay = 2 * kayma(D, r_, i_) if slipaj else 0.0
        out[a:a + parca] = sonuc - KOMISYON - kay - yon * fund
    return out


def tekil(D, rs, is_, bekle=72):
    """Aynı coin `bekle` saat dolmadan tekrar işlem açmaz (canlıdaki gibi)."""
    rs = np.asarray(rs); is_ = np.asarray(is_)
    o = np.lexsort((rs, is_)); rs, is_ = rs[o], is_[o]
    son = {}; k = []
    for j, (r, i) in enumerate(zip(rs.tolist(), is_.tolist())):
        if i - son.get(r, -10 ** 9) >= bekle:
            k.append(j); son[r] = i
    k = np.array(k, int)
    return rs[k], is_[k]


def sinyaller(D, M, bas=24 * 60, son_bosluk=24 * 8):
    """R×N bool maske → (rs, is_). İlk 60 gün (göstergeler ısınsın) ve son 8 gün (sonuç belli değil) atılır."""
    M = M & D["var"]
    M[:, :bas] = False; M[:, D["N"] - son_bosluk:] = False
    rs, is_ = np.nonzero(M)
    return rs, is_


# ============================================================================ RAPOR
def _seri_kayip_ihtimali(p_kazan, uzunluk=5, islem=50, deneme=20000, rng=None):
    rng = rng or np.random.default_rng(1)
    x = rng.random((deneme, islem)) >= p_kazan
    run = np.zeros(deneme, int); en = np.zeros(deneme, int)
    for k in range(islem):
        run = np.where(x[:, k], run + 1, 0); en = np.maximum(en, run)
    return (en >= uzunluk).mean()


def rapor(D, ad, rs, is_, yon, tp=None, sl=0.15, h=72, iz=None, cikis=None, bolme=None, piyasa_ornek=600, seed=7):
    """Standart sıkı rapor. Dönüş: (satır_metni, sözlük). bolme: eğitim/sınav sınırı (saat indeksi)."""
    rng = np.random.default_rng(seed)
    N = D["N"]
    if len(rs) < 10:
        return f"| {ad} | {len(rs)} işlem (az) |", {"n": len(rs)}
    net = sim(D, rs, is_, yon, tp, sl, h, iz, cikis)
    gec = sim(D, rs, np.minimum(is_ + 1, N - 1), yon, tp, sl, h, iz, cikis)
    import pandas as pd
    ev = pd.Series(net).groupby(is_).mean()
    gun = (is_.max() - is_.min()) / 24 + 1
    # piyasa: aynı anlarda bütün (o an işlem gören) coinlere aynı işlem
    anlar = np.unique(is_)
    if len(anlar) > piyasa_ornek:
        anlar = np.sort(rng.choice(anlar, piyasa_ornek, replace=False))
    pr, pi = [], []
    for i in anlar:
        v = np.nonzero(D["var"][:, i] & (D["Q24"][:, i] > 3e6))[0]       # (denetim 2026-12-13) stratejilerle aynı likit evren
        v = v[v != 0]
        pr.append(v); pi.append(np.full(len(v), i))
    pr, pi = np.concatenate(pr), np.concatenate(pi)
    tp_p = float(np.median(tp)) if tp is not None and np.ndim(tp) else tp      # dizi hedefler → piyasa için ortanca
    sl_p = float(np.median(sl)) if np.ndim(sl) else sl
    pnet = sim(D, pr, pi, yon, tp_p, sl_p, h, iz, cikis)
    piy = pd.Series(pnet).groupby(pi).mean()
    fark = ev.reindex(piy.index) - piy
    fark = fark.dropna()
    t_ = fark.mean() / (fark.std(ddof=1) / np.sqrt(len(fark))) if len(fark) > 2 and fark.std(ddof=1) > 0 else np.nan
    yil = pd.Series(net).groupby((D["t0"] // SAAT + is_) // (24 * 365.25) + 1970).mean()
    b30 = btc_getiri(D, 720)[is_]
    yari = np.median(is_)
    st = {"n": len(net), "gunde": len(net) / gun, "kar": (net > 0).mean(), "olay": len(ev), "olay_kar": (ev > 0).mean(),
          "ort": net.mean(), "ortanca": np.median(net), "piyasa": piy.mean(), "t": t_, "gec": gec.mean(),
          "yari1": net[is_ < yari].mean(), "yari2": net[is_ >= yari].mean(),
          "btc_up": net[b30 > 0].mean() if (b30 > 0).any() else np.nan, "btc_dn": net[b30 <= 0].mean() if (b30 <= 0).any() else np.nan,
          "yillar": {int(k): float(v) for k, v in yil.items()}, "artı_yil": int((yil > 0).sum()), "yil_say": len(yil),
          "seri5": _seri_kayip_ihtimali((net > 0).mean())}
    if bolme is not None:
        tr, te = is_ < bolme - h, is_ >= bolme
        for k_, m in (("egitim", tr), ("sinav", te)):
            if m.sum() >= 5:
                e2 = pd.Series(net[m]).groupby(is_[m]).mean()
                st[k_] = (int(m.sum()), float((net[m] > 0).mean()), float((e2 > 0).mean()), float(net[m].mean()))
    gecti = (st["kar"] >= 0.70 and st["olay_kar"] >= 0.65 and st["ort"] > 0 and st["yari1"] > 0 and st["yari2"] > 0
             and st["ort"] > st["piyasa"] + 0.002 and st["gec"] > 0 and st["artı_yil"] >= st["yil_say"] - 1)
    st["gecti"] = gecti
    yil_txt = " ".join(f"{k % 100:02d}:{v * 100:+.1f}" for k, v in st["yillar"].items())
    sin = st.get("sinav")
    sin_txt = f"{sin[0]} · %{sin[1] * 100:.0f} · {sin[3] * 100:+.2f}%" if sin else "—"
    satir = (f"| {ad} | {st['n']} ({st['gunde']:.1f}/gün) | %{st['kar'] * 100:.0f} / %{st['olay_kar'] * 100:.0f} | "
             f"**{st['ort'] * 100:+.2f}%** | {st['piyasa'] * 100:+.2f}% (t {st['t']:.1f}) | {st['yari1'] * 100:+.2f}% / {st['yari2'] * 100:+.2f}% | "
             f"{yil_txt} | {st['btc_up'] * 100:+.2f}% / {st['btc_dn'] * 100:+.2f}% | {st['gec'] * 100:+.2f}% | {sin_txt} | "
             f"%{st['seri5'] * 100:.0f} | {'✅' if gecti else '❌'} |")
    return satir, st


BASLIK = ["| Sistem | işlem | kârlı: işlem / olay | ort. net | piyasa (aynı anlar, t) | 1. / 2. yarı | yıllar | BTC30 ↑ / ↓ | 1s geç | sınav: işlem · kârlı · ort | 50 işlemde 5+ üst üste kayıp | GEÇTİ |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
ACIKLAMA = ("net = komisyon (%0.1) + slipaj (hacme göre) + gerçek funding düşülmüş. olay = aynı saatteki sinyaller tek işlem. "
            "piyasa = aynı anlarda BÜTÜN coinlere aynı işlem (t ≥ 2 → farkın şans olma ihtimali düşük). "
            "GEÇTİ = işlemlerin ≥%70'i ve olayların ≥%65'i kârlı, ort artı, iki yarı artı, piyasadan iyi, 1s geç artı, yılların hepsi (en çok 1 hariç) artı.")


def yaz(ad, satirlar):
    os.makedirs("test_sonuclari", exist_ok=True)
    open(os.path.join("test_sonuclari", ad), "w", encoding="utf-8").write("\n".join(satirlar) + "\n")
    print("\n".join(satirlar), flush=True)
