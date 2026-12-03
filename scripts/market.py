"""The equity index the signals are built for and evaluated against.
Default: Nasdaq Composite (^IXIC). Set the environment variable GFSI_MARKET=NDX to use the Nasdaq-100."""
import os

MARKETS = {
    'IXIC': dict(name='纳斯达克综合指数', short='纳指', yahoo='IXIC', fred='NASDAQCOM'),
    'NDX': dict(name='纳斯达克 100 指数', short='纳指 100', yahoo='NDX', fred=None),
}
CODE = os.environ.get('GFSI_MARKET', 'IXIC').upper()
if CODE not in MARKETS:
    raise SystemExit(f'GFSI_MARKET must be one of {list(MARKETS)}')
M = MARKETS[CODE]


def series(d):
    """daily closes of the chosen index; d is build_proxy.load_all() output"""
    s = d['y1'][M['yahoo']].dropna() if M['yahoo'] in d['y1'] else None
    if M['fred'] and M['fred'] in d['fred']:
        f = d['fred'][M['fred']].dropna()
        s = f if s is None else s.combine_first(f)
    if s is None:
        raise SystemExit(f'no data for {CODE}: run scripts/dl_yahoo.py first')
    return s[~s.index.duplicated(keep='last')].sort_index().rename(CODE)
