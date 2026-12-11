import json,sys,collections,statistics as st,tiktoken
sys.stdout.reconfigure(encoding='utf-8')
enc=tiktoken.get_encoding('cl100k_base'); T=lambda s:len(enc.encode(s,disallowed_special=()))
sub=json.load(open('analysis/generated/subset.json',encoding='utf-8')); order=json.load(open('samples/sample_ids.json'))
LM={json.loads(l)['question_id']:json.loads(l) for l in open('results/langmem/results.jsonl',encoding='utf-8')}
G={json.loads(l)['question_id']:json.loads(l) for l in open('results/graphiti/results.jsonl',encoding='utf-8')}
def c(m):
    v=m['value']['content']; return v if isinstance(v,str) else json.dumps(v)
by=collections.defaultdict(list)
for q in order:
    if q.endswith('_abs'): continue
    x=sub[q]; ans=[s for s,ss in zip(x['haystack_session_ids'],x['haystack_sessions']) if s in x['answer_session_ids'] and any(t.get('has_answer') for t in ss)]
    # langmem: memories touched by each answer session; need all answer sessions represented
    src=collections.defaultdict(set)
    for s in LM[q]['ingestion_log']:
        for ch in s['memory_changes'] or []: src[ch['key']].add(s['session_id'])
    covered=set(); lm_tok=0; lm_need=None
    for m in LM[q]['retrieved']:
        lm_tok+=T(c(m)); covered|=src[m['key']]&set(ans)
        if covered==set(ans): lm_need=(m['rank'],lm_tok); break
    rk={e['session_id']:(e['rank'],e['content']) for e in G[q]['retrieval']['candidate_trace']['episodes']['bm25']}
    eps=sorted(rk.values())
    ranks=[rk[s][0] for s in ans if s in rk]
    raw_need=None
    if len(ranks)==len(ans):
        k=max(ranks); raw_need=(k,sum(T(cn) for r,cn in eps if r<=k))
    by[x['question_type']].append((q,lm_need,raw_need))
for t,rows in by.items():
    print('==',t)
    for r in rows: print('  ',r)
    lm=[r[1][1] for r in rows if r[1]]; rw=[r[2][1] for r in rows if r[2]]
    print(f"   LangMem covered {len(lm)}/{len(rows)} median tok {st.median(lm) if lm else '-'} | raw covered {len(rw)}/{len(rows)} median tok {st.median(rw) if rw else '-'}")
