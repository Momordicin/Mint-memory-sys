import json,re,sys,collections
sys.stdout.reconfigure(encoding='utf-8')
sub=json.load(open('analysis/generated/subset.json',encoding='utf-8'))
order=json.load(open('samples/sample_ids.json'))
G={json.loads(l)['question_id']:json.loads(l) for l in open('results/graphiti/results.jsonl',encoding='utf-8')}
KW={'8e9d538c':'skein|yarn','faba32e5':'marinat|rib|Alex','e47becba':'Business Administration|degree|graduat','001be529':'asylum','c5e8278d':'Johnson|Winters|last name',
'945e3d21':'yoga','10e09553':'bass|Lake Michigan|fish','41698283':'lens','6a1eabeb':'5K|personal best|27:12|25:50','01493427':'postcard',
'gpt4_e05b82a6':'Mummy|Xcelerator|Space Mountain|Mako|Kraken|Manta|roller ?coaster','10d9b85a':'workshop|lecture|conference','e831120c':'Marvel|MCU|Star Wars',
'81507db6':'graduat','gpt4_2ba83207':'Thrive|Walmart|Trader Joe|Publix','gpt4_61e13b3c':"Farmers|Spring Fling",'gpt4_cd90e484':'binocular|goldfinch',
'2a1811e2':r"Holi|St\. Mary|mass",'71017277':'aunt|chandelier|jewel','eac54adc':'website|first client|contract',
'0862e8bf_abs':'hamster|Luna|cat','15745da0_abs':'vintage|film|camera','f4f1d8a4_abs':'dad|birthday gift|sister','ba358f49_abs':'Rachel|married|wedding',
'a96c20ee_abs':'poster|university|research','88432d0a_abs':'egg tart|bake','gpt4_70e84552_abs':'fence|cow|Peter','gpt4_93159ced_abs':'Google|job|work','gpt4_fe651585_abs':'Tom|Alex|parent|adopt'}
def run(q,P):
    x=sub[q]; r=G[q]; R=r['retrieval']; T=R['candidate_trace']; ans=set(x['answer_session_ids']); kw=re.compile(KW[q],re.I)
    sess=dict(zip(x['haystack_session_ids'],x['haystack_sessions']))
    names={}
    for lst in [R['final_topk_nodes'],*T['nodes'].values()]:
        for n in lst:
            if isinstance(n,dict): names[n['uuid']]=n['name']
    for p in R['reconstructed_bfs_paths']:
        for n in p['nodes']: names[n['uuid']]=n['name']
    eps={}
    for e in R['final_topk_episodes']+T['episodes']['bm25']: eps[e['session_id']]=e
    P(f"######## {q} [{x['question_type']}]\nQ: {x['question']}\nA: {x['answer']}")
    ep_rank={e['session_id']:e['rank'] for e in T['episodes']['bm25']}; ep_final={e['session_id']:e['rank'] for e in R['final_topk_episodes']}
    for sid in x['answer_session_ids']:
        chars=sum(len(t['content']) for t in sess[sid]); e=eps.get(sid)
        P(f"-- ev {sid}: {len(sess[sid])} turns {chars} chars | episode bm25 rank {ep_rank.get(sid)} final {ep_final.get(sid)} | edges extracted {len(e['raw']['entity_edges']) if e else '?'}")
    def lab(e):
        s=names.get(e['source_node_uuid'],'?'); t=names.get(e['target_node_uuid'],'?')
        ev='EV' if set(e.get('source_session_ids') or [])&ans else '  '
        k='K' if kw.search(e['fact']) else ' '
        return f"{ev}{k} [{s} -> {t}] {e['fact'][:200]}"
    for br in ['bm25','cosine','bfs']:
        L=T['edges'][br]; evs=[e for e in L if set(e.get('source_session_ids') or [])&ans]
        P(f"-- edges/{br}: {len(L)} cand, {len(evs)} from ev sessions, ranks {[e['rank'] for e in evs]}, kw-hits {[e['rank'] for e in L if kw.search(e['fact'])]}")
        for e in evs: P(f"     r{e['rank']} {lab(e)}")
    P("-- FINAL edges top10")
    for e in R['final_topk_edges']: P(f"   #{e['rank']} s={e.get('reranker_score')} {lab(e)}")
    P("-- FINAL nodes top10")
    for n in R['final_topk_nodes']: P(f"   #{n['rank']} s={n.get('reranker_score')} {'K' if kw.search(n['name']+' '+(n['raw'].get('summary') or '')) else ' '} {n['name']} :: {(n['raw'].get('summary') or '')[:150]}")
    P("-- FINAL episodes: "+' '.join(f"#{e['rank']}{'*' if e['session_id'] in ans else ''}" for e in R['final_topk_episodes']))
for q in (sys.argv[1:] or order):
    out=[]; run(q,out.append)
    open(f'analysis/generated/out/graphiti/{q}.txt','w',encoding='utf-8').write('\n'.join(out))
    if sys.argv[1:]: print('\n'.join(out))
