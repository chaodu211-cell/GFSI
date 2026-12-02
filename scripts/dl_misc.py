"""Other free sources: Cboe index histories, legacy Cboe put/call CSVs, STOXX VSTOXX,
ECB (yield curves, EONIA/ESTR, CISS) and the OFR Financial Stress Index."""
import os, time, requests
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw'); os.makedirs(RAW, exist_ok=True)
UA = {'User-Agent': 'Mozilla/5.0'}
JOBS = []
for s in ['VIX', 'VIX9D', 'VIX3M', 'VIX6M', 'VIX1Y', 'VVIX', 'SKEW', 'OVX', 'GVZ', 'VXEEM', 'VXEFA', 'VXFXI', 'VXEWZ',
          'VXN', 'RVX', 'VXD', 'VXSLV', 'VXGDX', 'COR1M', 'COR3M', 'DSPX', 'VIXEQ']:
    JOBS.append((f'cboe_{s}.csv', f'https://cdn.cboe.com/api/global/us_indices/daily_prices/{s}_History.csv'))
for f in ['totalpc', 'equitypc', 'indexpc', 'vixpc', 'etppc']:
    JOBS.append((f'cboe_old_{f}.csv', f'https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{f}.csv'))
JOBS += [('stoxx_h_v2tx.txt', 'https://www.stoxx.com/document/Indices/Current/HistoricalData/h_v2tx.txt'),
         ('ofr_fsi.csv', 'https://www.financialresearch.gov/financial-stress-index/data/fsi.csv')]
ECB = ['YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y', 'YC/B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y', 'YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M',
       'YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y', 'EON/D.EONIA_TO.RATE', 'EST/B.EU000A2X2A25.WT',
       'CISS/D.U2.Z0Z.4F.EC.SS_CIN.IDX', 'CISS/D.US.Z0Z.4F.EC.SS_CIN.IDX']
for k in ECB:
    fn = 'ecb_' + k.replace('/', '_') + '.csv'
    if k.startswith('CISS/'): fn = 'ecb_CISS_' + k.split('/', 1)[1] + '.csv'
    JOBS.append((fn, f'https://data-api.ecb.europa.eu/service/data/{k}?format=csvdata'))

if __name__ == '__main__':
    for fn, url in JOBS:
        for a in range(4):
            try:
                r = requests.get(url, headers=UA, timeout=120)
                if r.status_code == 200 and len(r.content) > 100:
                    open(os.path.join(RAW, fn), 'wb').write(r.content); print('ok  ', fn); break
                print('http', r.status_code, fn)
            except Exception as e:
                print('err ', fn, e)
            time.sleep(2 + 3 * a)
