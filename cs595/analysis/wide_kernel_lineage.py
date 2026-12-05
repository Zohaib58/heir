#!/usr/bin/env python3
"""Lineage of the 71-operand wide MAC kernels: plaintext split fusions, rotation fusions, input parameter, users.
Usage: wide_kernel_lineage.py <trace-dir>"""
import os, sys, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_wide_kernel import parse_module
from pathlib import Path

x = str(next(Path(sys.argv[1]).rglob('*.xplane.pb')))
comps, _ = parse_module(x)
ecid = max(comps, key=lambda c: len(comps[c][1]))
E = {d['id']: d for d in comps[ecid][1]}
order = {d['id']: i for i, d in enumerate(comps[ecid][1])}
wide = [
    d
    for d in comps[ecid][1]
    if d.get('op') == 'fusion'
    and d['src'].startswith('finite_field.py:625')
    and len(d['ops']) == 71
]
k = wide[0]


def show(d, depth=0, maxd=3):
  body = comps[d['called'][0]][1] if d['called'] else []
  print(
      '  ' * depth
      + f"{d['op']} {d['name']} {d['shape'][0]}{d['shape'][1]} src={d['src']} ops={len(d['ops'])}"
      + (
          f" body={dict(collections.Counter(b['op'] for b in body).most_common(8))}"
          if body
          else ''
      )
  )
  if depth < maxd:
    seen = set()
    for o in d['ops']:
      p = E[o]
      key = (p['op'], p['src'], str(p['shape']))
      if key in seen:
        continue
      seen.add(key)
      show(p, depth + 1, maxd)


pt = [E[o] for o in k['ops'] if E[o]['src'] == 'ptct_mul.py:188']
print('first two pt operands:')
show(pt[0], 0, 2)
show(pt[1], 0, 2)
print('same inputs?', pt[0]['ops'], pt[1]['ops'])
rot = [E[o] for o in k['ops'] if E[o]['src'] == 'herot.py:439']
print('rotation operand:')
show(rot[0], 0, 1)
print('distinct rot producers:', len({r['id'] for r in rot}))
print('\n--- deeper')
# entry params
params = [d for d in comps[ecid][1] if d['op'] == 'parameter']
print(
    'ENTRY params:', [(p['name'], p['shape']) for p in params][:6], len(params)
)


def thru(d):
  while (
      d['op']
      in ('copy-done', 'copy-start', 'bitcast', 'copy', 'get-tuple-element')
      and d['ops']
  ):
    d = E[d['ops'][0]]
  return d


ctp = [thru(E[o]) for o in k['ops'] if thru(E[o])['op'] == 'parameter']
print('kernel ct param:', [(c['name'], c['pnum'], c['shape']) for c in ctp])
same = [p for p in params if p['shape'][1] == [1, 2, 128, 128, 18]]
print('ENTRY params with this shape:', [(p['name'], p['pnum']) for p in same])
gte_src = collections.Counter(E[r['ops'][0]]['name'] for r in rot)
print('rot GTE parents:', len(gte_src), gte_src.most_common(3))


# walk rot producers up to herot.py:432 gathers
def ancestors(d, stop, lim=6):
  out = set()
  fr = [d]
  for _ in range(lim):
    nf = []
    for q in fr:
      for o in q['ops']:
        p = E[o]
        if p['src'] == stop:
          out.add(p['name'])
        else:
          nf.append(p)
    fr = nf
  return out


g = set()
for r in rot:
  g |= ancestors(r, 'herot.py:432')
print('distinct rotation gathers (herot.py:432) feeding kernel:', len(g))
# for all 15 kernels: does each use the same ENTRY parameter? and schedule position
for w in wide:
  ps = [
      (thru(E[o])['name'], thru(E[o])['pnum'])
      for o in w['ops']
      if thru(E[o])['op'] == 'parameter'
  ]
  nrot = sum(1 for o in w['ops'] if E[o]['src'] == 'herot.py:439')
  npt = sum(1 for o in w['ops'] if E[o]['src'] == 'ptct_mul.py:188')
  print(
      w['name'],
      'pos',
      order[w['id']],
      'entry-param operands:',
      ps,
      'rot comps',
      nrot,
      'pt arrays',
      npt,
  )
print('\n--- rotation operands resolved')


def thru2(d):
  hops = []
  while d['op'] in ('copy-done', 'copy-start', 'bitcast', 'copy') and d['ops']:
    hops.append(d['op'])
    d = E[d['ops'][0]]
  return d, hops


res = collections.Counter()
prods = collections.defaultdict(list)
for o in k['ops']:
  d, h = thru2(E[o])
  if d['op'] == 'get-tuple-element':
    par = E[d['ops'][0]]
    prods[(par['name'], par['src'])].append(
        (d['name'], d['shape'][1], tuple(h))
    )
for (n, s), v in prods.items():
  print(
      n,
      s,
      len(v),
      'outputs used; shapes',
      {str(x[1]) for x in v},
      'via',
      {x[2] for x in v},
  )
# for a rotation fusion: its body and inputs
rp = [n for (n, s) in prods if s == 'herot.py:439']
d = next(x for x in comps[ecid][1] if x['name'] == rp[0])
print('rot fusion', d['name'], 'outputs', d['shape'], 'n inputs', len(d['ops']))
for o in d['ops']:
  q, h = thru2(E[o])
  print('   in:', q['op'], q['name'], q['shape'], q['src'])
print('\n--- shared operands & users')


def rotset(w):
  s = set()
  for o in w['ops']:
    d, _ = thru2(E[o])
    if (
        d['op'] == 'get-tuple-element'
        and E[d['ops'][0]]['src'] == 'herot.py:439'
    ):
      s.add(E[d['ops'][0]]['name'])
  return s


r0 = rotset(wide[0])
print(
    'kernels sharing the same 15 rotation fusions:',
    sum(rotset(w) == r0 for w in wide),
    'of',
    len(wide),
)
ptin = lambda w: {
    E[o]['ops'][0] for o in w['ops'] if E[o]['src'] == 'ptct_mul.py:188'
}
print(
    'distinct pt-split fusions across 15 kernels:',
    len(set().union(*[ptin(w) for w in wide])),
)
users = collections.defaultdict(list)
for d in comps[ecid][1]:
  for o in d['ops']:
    users[o].append(d)
for w in wide[:3]:
  u = users[w['id']]
  print(w['name'], '-> users:', [(x['op'], x['name'], x['src']) for x in u][:4])
# constants in pt split fusion
f = next(x for x in comps[ecid][1] if x['name'] == 'and_bitcast_fusion.208')
body = comps[f['called'][0]][1]
print(
    'pt split body:',
    [
        (b['op'], b['shape'])
        for b in body
        if b['op'] in ('constant', 'and', 'shift-right-logical', 'parameter')
    ],
)
print(
    'pt split inputs:',
    [
        (
            thru2(E[o])[0]['op'],
            thru2(E[o])[0]['name'],
            thru2(E[o])[0]['shape'],
            thru2(E[o])[0]['src'],
        )
        for o in f['ops']
    ],
)


# does the rotation chain trace to the input param?
def reaches(d, target='param', lim=40):
  fr = [d]
  seen = set()
  for depth in range(lim):
    nf = []
    for q in fr:
      for o in q['ops']:
        if o in seen:
          continue
        seen.add(o)
        p = E[o]
        if p['name'] == target:
          return depth
        nf.append(p)
    fr = nf
  return None


rf = next(x for x in comps[ecid][1] if x['name'] == 'select_bitcast_fusion.61')
print(
    'rotation fusion reaches input param at depth:',
    reaches(rf),
    ' size of ancestor search ok',
)
