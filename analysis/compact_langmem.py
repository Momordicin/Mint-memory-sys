import json, collections, sys
import sys; sys.stdout.reconfigure(encoding="utf-8")
sub=json.load(open('analysis/generated/subset.json',encoding='utf-8'))
LM={json.loads(l)['question_id']:json.loads(l) for l in open('results/langmem/results.jsonl',encoding='utf-8')}
def content(v):
    c=v.get('content'); c=c.get('content') if isinstance(c,dict) else c
    return c if isinstance(c,str) else json.dumps(c,ensure_ascii=False)
for q in sys.argv[1:]:
    x=sub[q]; r=LM[q]; ans=set(x['answer_session_ids'])
    sess=dict(zip(x['haystack_session_ids'],x['haystack_sessions']))
    dates=dict(zip(x['haystack_session_ids'],x['haystack_dates']))
    hist=collections.defaultdict(list)
    for i,s in enumerate(r['ingestion_log']):
        for ch in s['memory_changes'] or []: hist[ch['key']].append((i,s['session_id'],content(ch['value'])))
    final={m['key']:content(m['value']) for m in r['all_memories']}
    print(f"\n######## {q} [{x['question_type']}] Qdate {x['question_date']}\nQ: {x['question']}\nA: {x['answer']}")
    order=[s['session_id'] for s in r['ingestion_log']]
    for sid in x['answer_session_ids']:
        print(f"-- ev {sid} #{order.index(sid)} {dates[sid]}")
        for ti,t in enumerate(sess[sid]):
            if t.get('has_answer'): print(f"   turn{ti}: {t['content'][:420]}")
        for k,h in hist.items():
            if any(e[1]==sid for e in h):
                print(f"   key {k[:6]} chain={[e[0] for e in h]} final={'kept' if k in final else 'GONE'}")
                for e in h:
                    if e[1]==sid or len(h)>1: print(f"     v{e[0]}{'*' if e[1]==sid else ''}: {e[2][:int(sys.argv[0:1] and 700)]}")
    print("-- top10")
    for m in r['retrieved']:
        srcs=[e[1] for e in hist[m['key']]]
        print(f"   #{m['rank']} {m['score']:.3f} {'EV ' if set(srcs)&ans else '   '}{m['key'][:6]} {content(m['value'])[:130]}")
