"""Extract human X-Bow 3.0 player-matches from payloads -> hum.pkl"""
import glob,json,pickle,re,sys,os
import pyarrow.parquet as pq, pyarrow.compute as pc
D={"x-bow","tesla","knight","archers","fireball","skeletons","electro-spirit","the-log"}
base=lambda k:re.sub(r"-(ev\d|hero)$","",k)
out=[]
for f in sorted(glob.glob("data/il_replay_1115/replays/*.parquet")):
    t=pq.read_table(f,columns=["replay_tag","battle_type","ranked_league","payload_json"])
    p=t["payload_json"]
    m=pc.and_(pc.match_substring(p,'"x-bow'),pc.and_(pc.match_substring(p,'"tesla'),pc.match_substring(p,'"electro-spirit')))
    t=t.filter(m)
    for r in t.to_pylist():
        P=json.loads(r["payload_json"]); b=P["battle"]
        for me,op in (("team","opponent"),("opponent","team")):
            mp=b[me]["players"][0]; o=b[op]["players"][0]
            if {base(c["card_key"]) for c in mp["deck"]}!=D: continue
            ev=[]
            for e in P["events"]:
                if e["kind"]!="play_card": ev.append((e["replay_tick_20hz"]/20,e["side"]==me,"@"+str(e.get("card_key")),None,None)); continue
                c=e.get("coordinates") or {}; w=(c.get("raw_royaleapi_units") or {})
                x,y=w.get("x"),w.get("y")
                if x is None: x=y=None
                else:
                    x,y=x/1000,y/1000
                    if (me=="opponent")!=(int(e["source_fields"].get("data_i") or 0)==1): x,y=18-x,32-y
                ev.append((e["replay_tick_20hz"]/20,e["side"]==me,base(e["card_key"]),x,y))
            ev.sort(key=lambda e:e[0])
            out.append(dict(tag=r["replay_tag"],league=r["ranked_league"],type=r["battle_type"],ev=ev,crowns=(b[me]["crowns"],b[op]["crowns"]),
              mdeck=[(c["card_key"],c["level"]) for c in mp["deck"]],odeck=[(c["card_key"],c["level"]) for c in o["deck"]],
              mhp=mp.get("source_final_tower_hp"),ohp=o.get("source_final_tower_hp"),mt=mp.get("tower_card"),ot=o.get("tower_card")))
    print(f[-12:],len(out),flush=True)
pickle.dump(out,open(os.path.dirname(os.path.abspath(__file__))+"/hum.pkl","wb"))
