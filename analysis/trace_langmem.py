import json, collections
sub=json.load(open('analysis/generated/subset.json',encoding='utf-8'))
order=json.load(open('samples/sample_ids.json'))
LM={}
for l in open('results/langmem/results.jsonl',encoding='utf-8'):
    r=json.loads(l); LM[r['question_id']]=r
def content(v):
    c=v.get('content')
    if isinstance(c,dict): c=c.get('content')
    return c if isinstance(c,str) else json.dumps(c,ensure_ascii=False)
summary=[]
for q in order:
    x=sub[q]; r=LM[q]; ans_s=set(x['answer_session_ids'])
    sess={sid:s for sid,s in zip(x['haystack_session_ids'],x['haystack_sessions'])}
    hist=collections.defaultdict(list)   # key -> [(idx,sid,content)]
    for i,s in enumerate(r['ingestion_log']):
        for ch in s['memory_changes'] or []:
            hist[ch['key']].append((i,s['session_id'],content(ch['value'])))
    final={m['key']:content(m['value']) for m in r['all_memories']}
    out=[]
    P=out.append
    P(f"# {q} [{x['question_type']}]\nQ: {x['question']}\nA: {x['answer']}\nQdate: {x['question_date']}\nanswer sessions: {x['answer_session_ids']}\n")
    order_s=[s['session_id'] for s in r['ingestion_log']]
    for sid in x['answer_session_ids']:
        idx=order_s.index(sid) if sid in order_s else None
        date=x['haystack_dates'][x['haystack_session_ids'].index(sid)]
        P(f"## evidence session {sid} (ingest #{idx}/{len(order_s)}, date {date}, {len(sess[sid])} turns)")
        for ti,t in enumerate(sess[sid]):
            if t.get('has_answer'):
                P(f"  [has_answer turn {ti} {t['role']}] {t['content'][:1500]}")
        keys=[k for k,h in hist.items() if any(e[1]==sid for e in h)]
        P(f"  memories written in this session: {len(keys)}")
        for k in keys:
            h=hist[k]
            P(f"  - key {k[:8]} versions={len(h)} sessions={[ (e[0],e[1]) for e in h]}")
            for e in h:
                tag='  (THIS)' if e[1]==sid else ''
                P(f"      v@{e[0]} {e[1]}{tag}: {e[2][:900]}")
            P(f"      final: {final.get(k,'<GONE>')[:900]}")
    P("## retrieved top-10")
    for m in r['retrieved']:
        k=m['key']; h=hist[k]
        srcs=[e[1] for e in h]
        ev=[s for s in srcs if s in ans_s]
        P(f"  #{m['rank']} score={m['score']:.3f} key={k[:8]} from={srcs} {'EVIDENCE' if ev else ''}\n     {content(m['value'])[:600]}")
    P(f"## totals: memories final={len(final)} keys={len(hist)} updates={sum(len(h)-1 for h in hist.values())}")
    open(f'analysis/generated/out/langmem/{q}.txt','w',encoding='utf-8').write('\n'.join(out))
print('ok')
