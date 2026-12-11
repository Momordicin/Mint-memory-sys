import json,collections,re,sys
sys.stdout.reconfigure(encoding='utf-8')
sub=json.load(open('analysis/generated/subset.json',encoding='utf-8'))
order=json.load(open('samples/sample_ids.json'))
G={json.loads(l)['question_id']:json.loads(l) for l in open('results/graphiti/results.jsonl',encoding='utf-8')}
agg=collections.Counter(); per=[]
for q in order:
    r=G[q]; R=r['retrieval']; T=R['candidate_trace']; ans=set(sub[q]['answer_session_ids'])
    names={}
    for lst in [R['final_topk_nodes'],*[v for k,v in T['nodes'].items() if k!='bfs_origins']]:
        for n in lst: names[n['uuid']]=n['name']
    for p in R['reconstructed_bfs_paths']:
        for n in p['nodes']: names[n['uuid']]=n['name']
    src={br:{e['uuid'] for e in T['edges'][br]} for br in ['bm25','cosine','bfs']}
    ev_edges_extracted=0
    eps={e['session_id']:e for e in R['final_topk_episodes']+T['episodes']['bm25']}
    for s in ans:
        if s in eps: ev_edges_extracted+=len(eps[s]['raw']['entity_edges'] or [])
    row=dict(q=q,typ=sub[q]['question_type'][:5],ev_extracted=ev_edges_extracted)
    fe=R['final_topk_edges']
    row['final_ev']=sum(bool(set(e.get('source_session_ids') or [])&ans) for e in fe)
    row['bfs_only']=sum(e['uuid'] in src['bfs'] and e['uuid'] not in src['bm25']|src['cosine'] for e in fe)
    row['bfs_only_ev']=sum(e['uuid'] in src['bfs'] and e['uuid'] not in src['bm25']|src['cosine'] and bool(set(e.get('source_session_ids') or [])&ans) for e in fe)
    row['assistant_edge']=sum('assistant' in (names.get(e['source_node_uuid'],'')+names.get(e['target_node_uuid'],'')).lower() or bool(re.match(r'(the )?assistant',e['fact'],re.I)) for e in fe)
    row['user_hub']=sum(names.get(e['source_node_uuid'],'').lower()=='user' or names.get(e['target_node_uuid'],'').lower()=='user' for e in fe)
    bfs_src=collections.Counter(names.get(e['source_node_uuid'],'?') for e in T['edges']['bfs'])
    row['bfs_from_user_or_asst']=bfs_src.get('user',0)+bfs_src.get('assistant',0)
    row['bfs_ev']=sum(bool(set(e.get('source_session_ids') or [])&ans) for e in T['edges']['bfs'])
    row['cand_ev']={br:sum(bool(set(e.get('source_session_ids') or [])&ans) for e in T['edges'][br]) for br in ['bm25','cosine']}
    sc=[round(e.get('reranker_score') or 0,3) for e in fe]; row['tie_groups']=len(fe)-len(set(sc))
    per.append(row)
    for k in ['final_ev','bfs_only','bfs_only_ev','assistant_edge','user_hub','bfs_from_user_or_asst','bfs_ev','tie_groups']: agg[k]+=row[k]
for x in per: print(x)
print(dict(agg),'final slots',10*len(order),'bfs cand',20*len(order))
