from lib import *
S=[("auto24",1,20,48),("auto24",5,75,102),("auto24",7,80,128),("auto26",1,6,26),("auto26",1,125,150),("auto26",4,90,112),("auto26",4,125,156),("auto26",5,130,158),("auto26",7,55,90),("auto26",7,100,117),("auto27",1,6,44),("auto27",2,20,45),("auto27",5,85,112),("auto27",5,185,201),("auto27",7,20,50),("auto27",8,70,108),("auto27",8,30,50)]
for run,n,a,b in S:
    m=next(m for m in pickle.load(open(P+"ag.pkl","rb")) if m["run"]==run and m["n"]==n)
    print(run,n," ".join("%.0f:%s%s(%.0f,%.0f)e%s"%(r["reads"]["t_sec"],r["decision"]["card"],"/"+r["decision"]["rule"] if r["decision"].get("rule") else "",r["decision"]["x"]*18,r["decision"]["y"]*32,r["reads"]["elixir"]) for r in m["rows"] if r["decision"]["play"] and a<=r["reads"]["t_sec"]<=b))
