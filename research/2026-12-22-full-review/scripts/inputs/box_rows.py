import sys,io,json,numpy as np,glob
sys.path.insert(0,'.')
from pipeline import vocab, dataset_gen as DG, obs_contract as OC
orig=vocab.engine_unit_id
B={'skeleton_army':[(1e9,'skeletons')],'witch':[(400,'skeletons')],'furnace':[(400,'fire_spirit')],'goblin_gang':[(170,'spear_goblins'),(1e9,'goblins')],
'tombstone':[(200,'skeletons')],'goblin_hut':[(400,'spear_goblins')],'night_witch':[(300,'bats')],'skeleton_barrel':[(150,'skeletons')],'minion_horde':[(1e9,'minions')],
'battle_ram':[(850,'barbarians')],'barbarian_hut':[(850,'barbarians')],'goblin_giant':[(170,'spear_goblins'),(400,'goblins')],'goblin_drill':[(400,'goblins')],'three_musketeers':[(1e9,'musketeer')],'goblin_curse':[(1e9,'goblins')],'elixir_blob':[(1e9,'elixir_golemite')]}
mode=[0]; HP=[]
def f(name,mhp=None):
    c=orig(name,mhp)
    if not mode[0] or c is None or mhp is None: return c
    k=vocab.UNIT_VOCAB[c]
    for top,b in B.get(k,()):
        if mhp<top: return vocab._ID[b]
    return c
vocab.engine_unit_id=f
z=np.load('data/gen/xbow30_ft_ws80.npz'); tags=z['tags']; val=set(tags[np.unique(z['rep'][z['split']==1])])
import re
F={}
for d in ('all','parent'):
    for p in glob.glob(f'scratchpad/gauntlet/ext/corpus_il/{d}/*.json.gz'): F[p.split('replay_')[-1][:-8]]=p
fs=sorted({F[k] for t in val for k in (str(t),str(t).replace('replay_','').replace('-','')) if k in F})[:int(sys.argv[1])]
out={k:[] for k in ('tok','tokb','n','sc','hand_card','hand_form','next_card','next_form','deck_card','deck_form','past','y_gate','y_card','y_xy','tick','rep')}
gid=DG.checkpoint_gid(json.loads(open('data/gen/gen_35k_ws80.json').read())['card_vocab'])
for i,p in enumerate(fs):
    mode[0]=0; a=DG.replay_rows(p,80,20,0,1,'xbow30',True); mode[0]=1; b=DG.replay_rows(p,80,20,0,1,'xbow30',True)
    if 'sc' not in a or not len(a['sc']): print(a.get('error') or a.get('skip'),file=sys.stderr); continue
    lut=np.array([gid[k] for k in a['keys']]+[0],np.int16)
    assert (a['n_tok']==b['n_tok']).all() and np.allclose(a['tok'][:,4:6],b['tok'][:,4:6])
    out['tok'].append(a['tok']); out['tokb'].append(b['tok'][:,0]); out['n'].append(a['n_tok']); out['sc'].append(a['sc'])
    for k in ('hand_card','next_card'): out[k].append(lut[a[k]])
    for k in ('hand_form','next_form','y_gate','y_xy','tick'): out[k].append(a[k])
    dc=lut[a['deck_card']]; o=np.argsort(dc,1,kind='stable'); out['deck_card'].append(np.take_along_axis(dc,o,1)); out['deck_form'].append(np.take_along_axis(a['deck_form'],o,1))
    out['past'].append(np.concatenate([lut[a['past_card']][...,None].astype(np.float32),a['past_form'][...,None].astype(np.float32),a['past_xydt']],-1))
    out['y_card'].append(lut[a['y_card']]); out['rep'].append(np.full(len(a['sc']),i))
bio=io.BytesIO(); np.savez_compressed(bio,**{k:np.concatenate(v) for k,v in out.items()}); sys.stdout.buffer.write(bio.getvalue())
