import sys, collections, json
from jax._src.profiler import ProfileData

pd = ProfileData.from_file(sys.argv[1])


def union(iv):
  t = 0
  cs = ce = None
  for s, e in sorted(iv):
    if ce is None or s > ce:
      if ce is not None:
        t += ce - cs
      cs, ce = s, e
    else:
      ce = max(ce, e)
  return t + ((ce - cs) if ce is not None else 0)


out = {}
for p in pd.planes:
  if p.name.startswith('/device:TPU:'):
    for l in p.lines:
      if l.name in ('XLA Modules', 'XLA Ops'):
        ev = [(e.start_ns, e.end_ns, e.name) for e in l.events]
        if not ev:
          continue
        names = collections.Counter(n.split('(')[0] for _, _, n in ev)
        out[p.name + '|' + l.name] = {
            'n': len(ev),
            'busy_ms': union([(a, b) for a, b, _ in ev]) / 1e6,
            'span_ms': (
                max(b for _, b, _ in ev) - min(a for a, _, _ in ev)
            ) / 1e6,
            'first': min(a for a, _, _ in ev),
            'last': max(b for _, b, _ in ev),
            'distinct': len(names),
            'top': names.most_common(12) if l.name == 'XLA Modules' else None,
        }
  if p.name.startswith('/host:CPU'):
    for l in p.lines:
      if l.name == 'python' or 'python' in l.name.lower():
        ev = list(l.events)
        c = collections.Counter(e.name for e in ev)
        out['host|' + l.name] = {'n': len(ev), 'top': c.most_common(15)}
print(json.dumps(out, indent=1, default=str))
