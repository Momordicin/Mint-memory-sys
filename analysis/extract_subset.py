import json
ids=json.load(open('samples/sample_ids.json'))
d=json.load(open('datasets/longmemeval/longmemeval_s_cleaned.json',encoding='utf-8'))
sub={x['question_id']:x for x in d if x['question_id'] in ids}
json.dump(sub,open('analysis/generated/subset.json','w',encoding='utf-8'),ensure_ascii=False)
x=sub['8e9d538c']; print(x['haystack_sessions'][0][0].keys())
for q,x in sub.items():
    ev=[(sid,i,t['role']) for sid,s in zip(x['haystack_session_ids'],x['haystack_sessions']) for i,t in enumerate(s) if t.get('has_answer')]
    print(q, x['answer_session_ids'], 'has_answer turns:',ev)
