import json, math, sys
def interp(pts, target):
    pts=sorted(pts)
    for (b0,p0),(b1,p1) in zip(pts,pts[1:]):
        lo,hi=sorted([math.log(p0),math.log(p1)])
        t=math.log(target)
        if lo<=t<=hi:
            return b0+(t-math.log(p0))/(math.log(p1)-math.log(p0))*(b1-b0)
    return None
r=json.load(open('research/quant/results.json'))
for model in ['qwen2.5-0.5b','smollm2-360m']:
    rr=[x for x in r if x['model']==model]
    ec=[(x['block_bpw'],x['ppl']) for x in rr if x['label'].startswith('ECSQ') and '+Had +GPTQ' in x['label'] and 'qmax' not in x['label']]
    ece=[(x['block_bpw_entropy'],x['ppl']) for x in rr if x['label'].startswith('ECSQ') and '+Had +GPTQ' in x['label'] and 'qmax' not in x['label']]
    print(model, sorted(ec))
    for x in rr:
        if x['label'].startswith('ECSQ') or x['label'].startswith('BF16'): continue
        print('  %-35s %.3f -> ECSQ %.3f (ent %.3f)'%(x['label'],x['block_bpw'], interp(ec,x['ppl']) or -1, interp(ece,x['ppl']) or -1))
    if model=='qwen2.5-0.5b':
        ec4=[(x['block_bpw'],x['ppl_c4']) for x in rr if x['label'].startswith('ECSQ') and '+Had +GPTQ' in x['label'] and x.get('ppl_c4')]
        for x in rr:
            if x.get('ppl_c4') and not x['label'].startswith('ECSQ'):
                print('  C4 %-35s %.3f -> %.3f'%(x['label'],x['ppl_c4'], interp(ec4,x['ppl_c4']) or -1))
r=json.load(open('research/quant/results_1p5b.json'))
for x in r: print('%-40s %.3f %.3f %.3f %s'%(x['label'],x['block_bpw'],x['ppl'],x['ppl_c4'],x.get('calib')))
ec=[(x['block_bpw'],x['ppl']) for x in r if x['label'].startswith('ECSQ') and '+Had +GPTQ' in x['label'] and 'seq' not in x['label']]
ec4=[(x['block_bpw'],x['ppl_c4']) for x in r if x['label'].startswith('ECSQ') and '+Had +GPTQ' in x['label'] and 'seq' not in x['label']]
for x in r:
    if not x['label'].startswith('ECSQ'):
        print('  %-35s wt %.3f c4 %.3f'%(x['label'],interp(ec,x['ppl']) or -1,interp(ec4,x['ppl_c4']) or -1))
