"""Writes columns two to five of Table D.1 from check_constants.json, rounded up.   python3 table_constants.py ../paper/tab_const.tex"""
import json, re, sys
from decimal import Decimal, ROUND_CEILING
c = json.load(open('../splines_results/check_constants.json')); f = sys.argv[1]; t = open(f).read()
up = lambda x, d: str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_CEILING))
def sig(x, n=4):                                     # n significant digits, siunitx notation
    x = Decimal(repr(x)); e = x.adjusted(); v = x.quantize(Decimal(1).scaleb(e-n+1), rounding=ROUND_CEILING); e = v.adjusted(); m = v.scaleb(-e).quantize(Decimal(1).scaleb(1-n)); return '%s' % m if e == 0 else '%se%d' % (m, e)
T = 1/(Decimal('1.02873566571441')); rows = {1: (up(c['C_1(delta), u=1/8'], 2), str((T+Decimal(repr(c['vartheta, u=1/8']))).quantize(Decimal('1e-5'), rounding=ROUND_CEILING)))}
for k in (2, 3, 4): rows[k] = (up(c['C%d' % k], 2), str((T**k).quantize(Decimal('1e-5'), rounding=ROUND_CEILING)))
for k in rows:
    a = re.search(r'^%d & ([^&]*) & ([^&]*) & ([^&]*) & ([^&]*) & ([^&]*)$' % k, t, re.M); s, o = (sig(c['sep'][str(k)]), sig(c['one'][str(k)])) if k > 1 else (a[3], a[4])
    t = t.replace(a[0], '%d & %s & %s & %s & %s & %s' % (k, *rows[k], s, o, a[5])); print('%d & %s & %s & %s & %s & %s' % (k, *rows[k], s, o, a[5]))
open(f, 'w').write(t)
