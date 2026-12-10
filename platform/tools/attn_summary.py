import json, glob, sys, os
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'attn-gpu-*.json')))[-2:]:
    r = json.load(open(f)); p = r.get('probe', {})
    print('==', f.split('/')[-1], 'flags+', [x for x in r.get('flags', []) if 'dawn' in x], 'error', r.get('error'))
    print('  info', {k: (p.get('info') or {}).get(k) for k in ('vendor', 'architecture', 'subgroupMatrix')}, 'f16', 'shader-f16' in p.get('features', []), 'asked', p.get('asked'))
    print('  before', r.get('nvidia_before'), 'after', r.get('nvidia_after'))
    for c in r.get('checks', []):
        if c['kernel'] not in ('matmul_f32', 'q6k_matmul') or not c.get('pass', True):
            print('  check', c['kernel'], c.get('fixture'), json.dumps(c.get('cfg')), ('%.2e' % c['rel_err']) if 'rel_err' in c else '', c.get('pass'), (c.get('error') or '')[:400])
    b = p.get('bench') or {}
    for x in [*b.get('warm', [])[-1:], *b.get('matmul', []), b.get('attention'), *b.get('attention_kernels', [])]:
        if x:
            c = x.get('card') or {}
            print('  ', x.get('kernel', x.get('type', 'v0/warm')), json.dumps(x.get('cfg')), x.get('Sq', x.get('S')), x.get('layout', ''), x.get('tflops'), (x.get('error') or '')[:300], '| %s C %s MHz %s W' % (c.get('temp_c'), c.get('sm_mhz'), c.get('power_w')))
