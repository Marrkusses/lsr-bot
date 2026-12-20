import numpy as np, pandas as pd
try:
    from numba import njit
except ImportError:  # laeuft auch ohne numba, nur langsamer
    def njit(*a, **k):
        return (lambda f: f) if not (len(a) == 1 and callable(a[0])) else a[0]

NAN = np.nan

def prep(df, kind):
    """df: UTC DatetimeIndex, columns open high low close. kind: 'btc' or 'spx'"""
    df = df.sort_index()
    ny = df.index.tz_convert('America/New_York')
    off = '30min' if kind == 'spx' else None
    def htf(rule, offset=None):
        r = df.resample(rule, offset=offset) if offset else df.resample(rule)
        a = r.agg({'high': 'max', 'low': 'min'}).dropna().shift(1)
        key = df.index.floor(rule) if not offset else (df.index - pd.Timedelta(offset)).floor(rule) + pd.Timedelta(offset)
        return a.reindex(key).values
    h1 = htf('1h', off)
    h4 = htf('4h', off)
    # daily (crypto: UTC day, SPX: NY date)
    dkey = (ny.date if kind == 'spx' else df.index.date)
    d = df.groupby(dkey).agg(o=('open', 'first'), h=('high', 'max'), l=('low', 'min'), c=('close', 'last')).shift(1)
    dd = d.reindex(dkey).values  # o h l c of previous day
    mins = ny.hour * 60 + ny.minute
    def sess(a, b):
        if a < b:
            ins = (mins >= a) & (mins < b)
        else:
            ins = (mins >= a) | (mins < b)
        ins = np.asarray(ins)
        start = ins & ~np.r_[False, ins[:-1]]
        sid = np.cumsum(start)
        g = pd.DataFrame({'h': df.high.values, 'l': df.low.values, 'sid': sid})[ins]
        agg = g.groupby('sid').agg(h=('h', 'max'), l=('l', 'min'))
        comp = sid - ins.astype(int)
        return agg.h.reindex(comp).values, agg.l.reindex(comp).values
    asH, asL = sess(20 * 60, 0)
    loH, loL = sess(2 * 60, 5 * 60)
    nyH, nyL = sess(9 * 60 + 30, 16 * 60)
    hiL = np.column_stack([h1[:, 0], h4[:, 0], asH, loH, nyH, dd[:, 1]]).astype(np.float64)
    loL = np.column_stack([h1[:, 1], h4[:, 1], asL, loL, nyL, dd[:, 2]]).astype(np.float64)
    o, h, l, c = [df[x].values.astype(np.float64) for x in ['open', 'high', 'low', 'close']]
    tr = np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values
    pdo, pdh, pdl, pdc = dd[:, 0], dd[:, 1], dd[:, 2], dd[:, 3]
    bias_mid = np.where(np.isnan(pdc), 0, np.where(pdc > (pdh + pdl) / 2, 1, -1)).astype(np.int64)
    bias_trend = np.where(np.isnan(pdc), 0, np.where(pdc > pdo, 1, -1)).astype(np.int64)
    kz = (((mins >= 120) & (mins < 300)) | ((mins >= 510) & (mins < 660)))
    return dict(o=o, h=h, l=l, c=c, atr=atr, hiL=hiL, loL=loL, bias_mid=bias_mid,
                bias_trend=bias_trend, kz=np.asarray(kz), t=df.index)

@njit(cache=True)
def run(o, h, l, c, atr, hiL, loL, bias, kz, lvlmask,
        piv, legLen, sweepWin, useBOS, useIF, fibMode, fibLvl, minRev,
        useFVG, useEQ, useBB, useOB, useOTE, minConf, entryWin,
        slBuf, minRR, fbRR, cost, kzFilter, beR=0.0):
    N = len(c); K = hiL.shape[1]
    tr_i = np.zeros(N, np.int64); tr_d = np.zeros(N, np.int64); tr_r = np.zeros(N); nt = 0
    tr_f = np.zeros((N, 3), np.int64)   # Merkmale je Trade: Level-Maske, Reversal-Maske, Confluence-Maske
    tSw = 0; tRv = 0; tCf = 0
    sSw = 0; lSw = 0
    lastSH = NAN; lastSL = NAN
    bTop = NAN; bBot = NAN; bBar = -1; sTop = NAN; sBot = NAN; sBar_ = -1
    enabled = useBOS + useIF + (1 if fibMode > 0 else 0)
    need = min(minRev, max(enabled, 1))
    # trade
    tDir = 0; tBar = -1; tE = 0.0; tSL = 0.0; tTP = 0.0; tRisk = 1.0; tBE = False
    # short setup
    sA = False; sB = 0; sExt = 0.0; sLeg = 0.0; sRg = 0.0; sBOS = False; sIF = False; sFib = False
    sRev = False; sRB = 0; sOT = NAN; sOB = NAN; sBT = NAN; sBBt = NAN; sBOk = False
    lA = False; lB = 0; lExt = 0.0; lLeg = 0.0; lRg = 0.0; lBOS = False; lIF = False; lFib = False
    lRev = False; lRB = 0; lOT = NAN; lOB = NAN; lBT = NAN; lBBt = NAN; lBOk = False
    start = max(legLen + 6, 2 * piv + 2)
    for i in range(start, N):
        # pivots
        j = i - piv
        mh = h[j]; ml = l[j]; isH = True; isL = True
        for k in range(j - piv, i + 1):
            if k != j:
                if h[k] > mh: isH = False
                if l[k] < ml: isL = False
        if isH: lastSH = mh
        if isL: lastSL = ml
        bearBOS = (not np.isnan(lastSL)) and c[i] < lastSL and c[i - 1] >= lastSL
        bullBOS = (not np.isnan(lastSH)) and c[i] > lastSH and c[i - 1] <= lastSH
        bearIF = (not np.isnan(bBot)) and c[i] < bBot
        bullIF = (not np.isnan(sTop)) and c[i] > sTop
        if bearIF: bTop = NAN; bBot = NAN
        if bullIF: sTop = NAN; sBot = NAN
        if l[i] > h[i - 2]: bTop = l[i]; bBot = h[i - 2]; bBar = i
        if h[i] < l[i - 2]: sTop = l[i - 2]; sBot = h[i]; sBar_ = i
        # leg extremes
        lv = 1e18; lo_off = 0; hv = -1e18; hi_off = 0
        for k in range(legLen):
            if l[i - k] < lv: lv = l[i - k]; lo_off = k
            if h[i - k] > hv: hv = h[i - k]; hi_off = k
        # trade mgmt
        if tDir != 0 and i > tBar:
            hitSL = l[i] <= tSL if tDir == 1 else h[i] >= tSL
            hitTP = h[i] >= tTP if tDir == 1 else l[i] <= tTP
            if hitSL or hitTP:
                risk = tRisk
                r = (tSL - tE) * tDir / risk if hitSL else abs(tTP - tE) / risk
                r -= cost * tE / risk
                tr_i[nt] = tBar; tr_d[nt] = tDir; tr_r[nt] = r
                tr_f[nt, 0] = tSw; tr_f[nt, 1] = tRv; tr_f[nt, 2] = tCf; nt += 1
                tDir = 0
            elif beR > 0 and not tBE:
                fav = (h[i] - tE) if tDir == 1 else (tE - l[i])
                if fav >= beR * tRisk:
                    tSL = tE; tBE = True
        # sweeps
        swH = False; swL = False; mH = 0; mL = 0
        for k in range(K):
            if lvlmask[k]:
                v = hiL[i, k]
                if not np.isnan(v) and h[i] > v and h[i - 1] <= v:
                    swH = True; mH |= (1 << k)
                v = loL[i, k]
                if not np.isnan(v) and l[i] < v and l[i - 1] >= v:
                    swL = True; mL |= (1 << k)
        allowS = bias[i] == 0 or bias[i] == -1; allowL = bias[i] == 0 or bias[i] == 1
        # ---- short
        if swH and allowS:
            if sA and not sRev:
                sExt = max(sExt, h[i]); sSw |= mH
            else:
                sA = True; sB = i; sExt = h[i]; sLeg = lv; sRg = l[i]; sSw = mH
                sBOS = False; sIF = False; sFib = False; sRev = False
                sOT = NAN; sOB = NAN; sBOk = False; sBT = NAN; sBBt = NAN
                for k in range(lo_off, lo_off + 6):
                    if c[i - k] < o[i - k]:
                        sBT = h[i - k]; sBBt = l[i - k]; break
        if sA and i > sB:
            sRg = min(sRg, l[i])
            if (not np.isnan(sBBt)) and c[i] < sBBt: sBOk = True
            if not sRev:
                sExt = max(sExt, h[i])
                if useBOS and bearBOS: sBOS = True
                if useIF and bearIF: sIF = True
                if fibMode == 1 and c[i] < sExt - (sExt - sLeg) * fibLvl: sFib = True
                cnt = int(sBOS) + int(sIF) + int(sFib)
                if cnt >= need or enabled == 0:
                    sRev = True; sRB = i
                    back = min(i - sB, 100)
                    for k in range(back + 1):
                        if c[i - k] > o[i - k]:
                            sOT = h[i - k]; sOB = l[i - k]; break
                elif i - sB > sweepWin:
                    sA = False
            elif i > sRB:
                if h[i] > sExt:
                    sA = False
                else:
                    eq = (sExt + sRg) / 2
                    cF = useFVG and (not np.isnan(sBot)) and sBar_ >= sB and h[i] >= sBot and c[i] <= sTop
                    cE = useEQ and h[i] >= eq
                    cO = useOB and (not np.isnan(sOB)) and h[i] >= sOB and c[i] <= sOT
                    cB = useBB and sBOk and h[i] >= sBBt and c[i] <= sBT
                    cT = useOTE and h[i] >= sRg + (sExt - sRg) * 0.705
                    n = int(cF) + int(cE) + int(cO) + int(cB) + int(cT)
                    okkz = (not kzFilter) or kz[i]
                    if n >= minConf and c[i] < o[i] and tDir == 0 and okkz:
                        e = c[i]; sl = sExt + atr[i] * slBuf; risk = sl - e
                        if risk > 0:
                            best = NAN
                            for k in range(K):
                                if lvlmask[k]:
                                    v = loL[i, k]
                                    if (not np.isnan(v)) and e - v >= minRR * risk:
                                        if np.isnan(best) or v > best: best = v
                            if np.isnan(best): best = e - fbRR * risk
                            tDir = -1; tBar = i; tE = e; tSL = sl; tTP = best; tRisk = risk; tBE = False
                            tSw = sSw; tRv = int(sBOS) + 2 * int(sIF) + 4 * int(sFib)
                            tCf = int(cF) + 2 * int(cE) + 4 * int(cO) + 8 * int(cB)
                        sA = False
                    elif i - sRB > entryWin:
                        sA = False
        # ---- long
        if swL and allowL:
            if lA and not lRev:
                lExt = min(lExt, l[i]); lSw |= mL
            else:
                lA = True; lB = i; lExt = l[i]; lLeg = hv; lRg = h[i]; lSw = mL
                lBOS = False; lIF = False; lFib = False; lRev = False
                lOT = NAN; lOB = NAN; lBOk = False; lBT = NAN; lBBt = NAN
                for k in range(hi_off, hi_off + 6):
                    if c[i - k] > o[i - k]:
                        lBT = h[i - k]; lBBt = l[i - k]; break
        if lA and i > lB:
            lRg = max(lRg, h[i])
            if (not np.isnan(lBT)) and c[i] > lBT: lBOk = True
            if not lRev:
                lExt = min(lExt, l[i])
                if useBOS and bullBOS: lBOS = True
                if useIF and bullIF: lIF = True
                if fibMode == 1 and c[i] > lExt + (lLeg - lExt) * fibLvl: lFib = True
                cnt = int(lBOS) + int(lIF) + int(lFib)
                if cnt >= need or enabled == 0:
                    lRev = True; lRB = i
                    back = min(i - lB, 100)
                    for k in range(back + 1):
                        if c[i - k] < o[i - k]:
                            lOT = h[i - k]; lOB = l[i - k]; break
                elif i - lB > sweepWin:
                    lA = False
            elif i > lRB:
                if l[i] < lExt:
                    lA = False
                else:
                    eq = (lExt + lRg) / 2
                    cF = useFVG and (not np.isnan(bTop)) and bBar >= lB and l[i] <= bTop and c[i] >= bBot
                    cE = useEQ and l[i] <= eq
                    cO = useOB and (not np.isnan(lOT)) and l[i] <= lOT and c[i] >= lOB
                    cB = useBB and lBOk and l[i] <= lBT and c[i] >= lBBt
                    cT = useOTE and l[i] <= lRg - (lRg - lExt) * 0.705
                    n = int(cF) + int(cE) + int(cO) + int(cB) + int(cT)
                    okkz = (not kzFilter) or kz[i]
                    if n >= minConf and c[i] > o[i] and tDir == 0 and okkz:
                        e = c[i]; sl = lExt - atr[i] * slBuf; risk = e - sl
                        if risk > 0:
                            best = NAN
                            for k in range(K):
                                if lvlmask[k]:
                                    v = hiL[i, k]
                                    if (not np.isnan(v)) and v - e >= minRR * risk:
                                        if np.isnan(best) or v < best: best = v
                            if np.isnan(best): best = e + fbRR * risk
                            tDir = 1; tBar = i; tE = e; tSL = sl; tTP = best; tRisk = risk; tBE = False
                            tSw = lSw; tRv = int(lBOS) + 2 * int(lIF) + 4 * int(lFib)
                            tCf = int(cF) + 2 * int(cE) + 4 * int(cO) + 8 * int(cB)
                        lA = False
                    elif i - lRB > entryWin:
                        lA = False
    return (tr_i[:nt], tr_d[:nt], tr_r[:nt], np.array([tDir, tBar, tE, tSL, tTP, tSw, tRv, tCf], np.float64),
            tr_f[:nt])

def stats(r):
    n = len(r)
    if n == 0:
        return dict(n=0, win=0, avgR=0, totR=0, pf=0, mdd=0)
    eq = np.cumsum(r); mdd = float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]))
    g = r[r > 0].sum(); ls = -r[r < 0].sum()
    return dict(n=n, win=float((r > 0).mean()), avgR=float(r.mean()), totR=float(r.sum()),
                pf=float(g / ls) if ls > 0 else 99.0, mdd=mdd)
