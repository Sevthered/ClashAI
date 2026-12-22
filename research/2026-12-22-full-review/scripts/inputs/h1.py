import json,collections,numpy as np
R='/private/tmp/claude-502/-Users-sebastian-ClashAI/bcaf9121-4e9e-4474-bc6c-356b440d8a5d/scratchpad/rev_inputs/'
C=collections.Counter(); lv=collections.Counter()
for l in open('data/live_logs/battlelog.jsonl'):
    b=json.loads(l); d=b['team'][0]['cards']
    C[tuple(sorted((c['name'],c.get('evolutionLevel')) for c in d if c.get('evolutionLevel') or c['name'] in('Knight',)))]+=1
    lv[tuple((c['name'],c['level']) for c in d)]+=1
for k,v in C.most_common(6): print(v,k)
print(lv.most_common(2))
o=[c for l in open('data/live_logs/battlelog.jsonl') for c in json.loads(l)['opponent'][0]['cards']]
print('opp evolutionLevel',collections.Counter(c.get('evolutionLevel') for c in o), 'levels',collections.Counter(c['level'] for c in o).most_common(8))
z=dict(np.load(R+'val_rows.npz')); g=json.load(open('data/gen/xbow30_ft_ws80.json'))['card_vocab']; 
for i in np.unique(z['deck_card']):
    f=z['deck_form'][z['deck_card']==i]; print(g[i],np.round(np.bincount(f,minlength=3)/len(f),3))
z2=np.load('data/gen/xbow30_ft_ws80.npz'); rep=z2['rep']; s=z2['side']; _,ix=np.unique(rep.astype(np.int64)*2+s,return_index=True); df=z2['deck_form'][ix]; dc=z2['deck_card'][ix]
print(collections.Counter(tuple((g[a],int(b)) for a,b in zip(x,y) if b) for x,y in zip(dc,df)).most_common(10), len(ix))
