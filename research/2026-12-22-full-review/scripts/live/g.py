import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
for m in allm():
    for r in m['recs']:
        d=r['decision']
        if d['play'] and (r['reads']['elixir'] is None or r.get('accepted') is False) and not (m['run']=='auto25' and m['n']==1):
            if m['run']=='auto27' and m['n']==4 and r['reads']['t_sec']>=292 and r['_line']>1505: continue
            print(m['run'],m['n'],'L',r['_line'],'t %.1f'%r['reads']['t_sec'],'host',r['t_host'],'txt',r['reads']['timer_text'],'el',r['reads']['elixir'],'hand',r['reads']['hand'],d['card'],'px',r.get('card_px'),r.get('cell_px'),'acc',r.get('accepted'),d.get('rule'))
m=[m for m in allm() if m['run']=='auto27' and m['n']==4][0]
print([ (e.get('screen'),e.get('tap'),round(e['time']-m['ev'][0]['time'],1),e['_line']) for e in m['ev'] if e.get('event')=='nav'][:6])
print([(r['_line'],r['reads']['t_sec'],r['reads']['elixir'],r['reads']['hand'],r['decision']['play'],r.get('accepted'),r['t_host']) for r in m['recs'] if r['reads']['t_sec']>=290][:14])
print(m['recs'][-1]['t_host']-[r for r in m['recs'] if r['reads']['t_sec']>=292][0]['t_host'])
