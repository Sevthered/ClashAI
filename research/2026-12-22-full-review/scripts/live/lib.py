import json,glob
def load(run):
    """-> list of matches; each {'n':.., 'recs':[..],'ev':[..]}; events outside included in order"""
    ms=[];cur=None;ev=[]
    for i,l in enumerate(open(f'/Users/sebastian/ClashAI/data/live_logs/{run}.jsonl')):
        r=json.loads(l); r['_line']=i+1
        if r.get('event')=='match_start':
            cur={'run':run,'n':len(ms)+1,'recs':[],'ev':[r],'line':i+1}; ms.append(cur)
        elif 'event' in r:
            if cur: cur['ev'].append(r)
            else: ev.append(r)
        else: cur['recs'].append(r)
    return ms
RUNS=['auto24','auto25','auto26','auto27']
def allm():
    return [m for r in RUNS for m in load(r)]
