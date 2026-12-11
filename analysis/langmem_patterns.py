import json,re,statistics as st,collections,tiktoken
enc=tiktoken.get_encoding('cl100k_base'); T=lambda s:len(enc.encode(s,disallowed_special=()))
sub=json.load(open('analysis/generated/subset.json',encoding='utf-8'))
order=json.load(open('samples/sample_ids.json'))
LM={json.loads(l)['question_id']:json.loads(l) for l in open('results/langmem/results.jsonl',encoding='utf-8')}
def c(m):
    v=m['value']['content']; return v if isinstance(v,str) else json.dumps(v)
META=re.compile(r"^\W*(CRITICAL|The AI|AI |Agent|Data quality|I (fabricated|repeatedly)|CONTRADICTION|NOTE|Assistant|Session (began|ended)|User occasionally|User tends to ask|Conversation)|fabricat|role.confusion|self-correction|the agent",re.I)
SPEC=re.compile(r"p~0\.\d|likely|suggests|inferred|possibly|Confidence|plausib|consistent with|may relate",re.I)
def words(s): return set(re.findall(r"[a-z0-9]+",s.lower()))
rows=[]
for q in order:
    r=LM[q]; mem=[c(m) for m in r['all_memories']]; top=[c(m) for m in r['retrieved']]
    meta=sum(bool(META.search(s[:400])) for s in mem); meta_top=sum(bool(META.search(s[:400])) for s in top)
    spec=sum(bool(SPEC.search(s)) for s in mem)
    W=[words(s) for s in mem]; dup=set()
    for i in range(len(W)):
        for j in range(i+1,len(W)):
            if len(W[i]|W[j]) and len(W[i]&W[j])/len(W[i]|W[j])>=0.6: dup|={i,j}
    Wt=[words(s) for s in top]
    duptop=sum(1 for i in range(len(Wt)) for j in range(i+1,len(Wt)) if len(Wt[i]&Wt[j])/max(1,len(Wt[i]|Wt[j]))>=0.6)
    ans=set(sub[q]['answer_session_ids'])
    keysrc=collections.defaultdict(set)
    for s in r['ingestion_log']:
        for ch in s['memory_changes'] or []: keysrc[ch['key']].add(s['session_id'])
    ev=[m['score'] for m in r['retrieved'] if keysrc[m['key']]&ans]
    nev=[m['score'] for m in r['retrieved'] if not keysrc[m['key']]&ans]
    rows.append(dict(q=q,t=sub[q]['question_type'][:6],n=len(mem),medtok=round(st.median(T(s) for s in mem)),meta=meta,meta_top=meta_top,spec=spec,dupmem=len(dup),duptop=duptop,
        margin=round(max(ev)-max(nev),3) if ev and nev else None))
for x in rows: print(x)
allm=sum(x['n'] for x in rows); print('total mem',allm,'meta',sum(x['meta'] for x in rows),'meta in top10',sum(x['meta_top'] for x in rows),'/',29*10,'spec',sum(x['spec'] for x in rows),'dup members',sum(x['dupmem'] for x in rows),'dup pairs in top10',sum(x['duptop'] for x in rows))
