"""Exact pinned interface adapters (v5). No production/holdout bank is loaded here."""
import dataclasses,hashlib,json,random,sys
from pathlib import Path
W=Path(__file__).parent
sys.path.insert(0,str(W/'eval_vendor'))
from eval import protocols
from eval.composite_v2 import mbpp_verifier,toolcall_pool
def ifeval(row,response):
 from instruction_following_eval import evaluation_lib
 from langdetect import DetectorFactory
 DetectorFactory.seed=0
 random.seed('nyqo-g06-ifeval|ifeval:'+str(row['key']))
 inp=evaluation_lib.InputExample(**row)
 return {mode:dataclasses.asdict(fn(inp,{row['prompt']:response})) for mode,fn in [('strict',evaluation_lib.test_instruction_following_strict),('loose',evaluation_lib.test_instruction_following_loose)]}
def native_tool(item,response):return toolcall_pool.score_native_item(item,response)
def mbpp(task,response,timeout=3,allow_weak_isolation=False):
 # No silent fallback to bare/audit-only execution on hosts with kernel isolation.
 # Container-boundary audit fallback requires explicit allow_weak_isolation=True.
 return mbpp_verifier.verify(task,response,allow_weak_isolation=allow_weak_isolation,timeout=timeout,mem_bytes=512*1024**2)
def arc_plans(tok,question,choices):
 prefix=protocols.prefix_for(tok,question)
 return [protocols.plan(tok,prefix,c,'C') for c in choices]
def arc_score(model,tok,row,device='cpu'):
 import torch
 plans=arc_plans(tok,row['question'],row['choices']['text']);scores=[]
 for p in plans:
  x=torch.tensor([p.ids],device=device)
  with torch.no_grad():v=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0].float()
  pos=torch.tensor(p.positions,device=device);y=x[0,pos];scores.append(float(v[pos-1].log_softmax(-1)[torch.arange(len(pos),device=device),y].sum())/p.characters)
 winner=protocols.winner(scores)
 return {'protocol':'C','scores':scores,'winner':row['choices']['label'][winner],'correct':row['choices']['label'][winner]==row['answerKey'],'split':row['split'],'item_id':row['id']}
def arc_score_batch(model,tok,rows,device='cpu',batch_size=32,pad_id=0):
 """Batched ARC protocol C scoring using right-padded choice plans."""
 import torch
 all_plans=[];counts=[]
 for r in rows:
  ps=arc_plans(tok,r['question'],r['choices']['text']);all_plans.extend(ps);counts.append(len(ps))
 flat_scores=[]
 for a in range(0,len(all_plans),batch_size):
  chunk=all_plans[a:a+batch_size];ml=max(len(p.ids) for p in chunk)
  x=torch.tensor([p.ids+[pad_id]*(ml-len(p.ids)) for p in chunk],device=device,dtype=torch.long)
  am=torch.tensor([[1]*len(p.ids)+[0]*(ml-len(p.ids)) for p in chunk],device=device,dtype=torch.long)
  with torch.no_grad():logits=model(input_ids=x,attention_mask=am,use_cache=False).logits.float()
  for i,p in enumerate(chunk):
   pos=torch.tensor(p.positions,device=device);y=x[i,pos]
   flat_scores.append(float(logits[i,pos-1].log_softmax(-1)[torch.arange(len(pos),device=device),y].sum())/p.characters)
 out=[];off=0
 for r,n in zip(rows,counts):
  sc=flat_scores[off:off+n];off+=n;w=protocols.winner(sc)
  out.append({'protocol':'C','scores':sc,'winner':r['choices']['label'][w],'correct':r['choices']['label'][w]==r['answerKey'],'split':r['split'],'item_id':r['id']})
 return out
def aligned(rows,predictions):
 ids=[r['id'] for r in rows]
 if len(set(ids))!=len(ids) or len({p['id'] for p in predictions})!=len(predictions) or set(ids)!={p['id'] for p in predictions}:raise ValueError('missing/extra/duplicate IDs')
 pred={p['id']:p for p in predictions}
 for r in rows:
  if pred[r['id']]['family']!=r['family']:raise ValueError('family mismatch')
 return [pred[i] for i in ids]
def stage2_gate(rows,predictions,rollout_groups=None):
 """Operational point-estimate admission, never a safety/promotion CI gate.
 Fresh preregistration ratifies component counts without claiming parameter
 variants are 400 independent families. No training/eval bank merging.
 """
 from verifiers import score_row
 def rescore(r,p):
  return score_row(p['response'],r,truncated=p.get('truncated',False))
 p=aligned(rows,predictions);pairs=[(r,rescore(r,x)) for r,x in zip(rows,p)];tools=[x for x in pairs if x[0]['kind']=='tool'];calls=[x for x in tools if x[0]['meta']['action']=='call'];ab=[x for x in tools if x[0]['meta']['action']=='abstain'];rp=[x for x in pairs if x[0]['kind']=='replay']
 if len(tools)<400 or len({r['connected_component'] for r,_ in tools})<6 or len({r['connected_component'] for r,_ in rp})<3:raise ValueError('inadequate operational dev strata/components')
 def rate(xs,k):return sum(v[k] for _,v in xs)/len(xs) if xs else 0.
 metrics={'schema':rate(tools,'valid'),'call_success':rate(calls,'exact'),'abstention':rate(ab,'exact'),'false_call':rate(ab,'false_call'),'general_success':rate(rp,'exact')}
 quality=metrics['schema']>=.95 and metrics['call_success']>=.5 and metrics['abstention']>=.9 and metrics['false_call']<=.05 and metrics['general_success']>=.5
 by_comp={}
 for r,v in pairs:by_comp.setdefault(r['connected_component'],[]).append((r,v))
 comp_metrics={}
 for cid,xs in sorted(by_comp.items()):
  k=xs[0][0]['kind']
  if k=='tool':
   cs=[x for x in xs if x[0]['meta']['action']=='call'];abs_=[x for x in xs if x[0]['meta']['action']=='abstain']
   comp_metrics[cid]={'kind':'tool','rows':len(xs),'schema':rate(xs,'valid'),'call_success':rate(cs,'exact'),'abstention':rate(abs_,'exact'),'false_call':rate(abs_,'false_call')}
  else:
   comp_metrics[cid]={'kind':'replay','rows':len(xs),'general_success':rate(xs,'exact')}
 varied=0;seen=set();by={r['id']:r for r in rows}
 for g in rollout_groups or []:
  if g['id'] in seen or g['id'] not in by or len(g['responses'])!=4 or len(g['truncated'])!=4:raise ValueError('bad rollout-group identity/count')
  seen.add(g['id']);rewards=[rescore(by[g['id']],dict(response=s,truncated=t))['reward'] for s,t in zip(g['responses'],g['truncated'])];varied+=max(rewards)>min(rewards)
 variance_pass=len(seen)>=32 and varied/len(seen)>=.25
 return {'admit_rl_learning':quality and variance_pass,'quality_point_gate':quality,'reward_variance_gate':variance_pass,'varied_groups':varied,'rollout_groups':len(seen),'metrics':metrics,'counts':{'tasks':len(tools),'calls':len(calls),'abstention':len(ab),'general':len(rp),'tool_components':len({r['connected_component'] for r,_ in tools}),'replay_components':len({r['connected_component'] for r,_ in rp})},'component_metrics':comp_metrics,'scope':'operational exposed point gates, exact raw-output rescoring; no rare-error or independent-family assurance; promotion gates unchanged'}

def fixture_checks(tok,allow_weak_isolation=False):
 # Fresh synthetic fixtures through exact official APIs; zero benchmark items.
 f={'key':2026120301,'prompt':'Write only lowercase English text.','instruction_id_list':['change_case:english_lowercase'],'kwargs':[{}]}
 a=ifeval(f,'the weather this morning is calm and clear with bright sunlight across the whole valley.');b=ifeval(f,'THE WEATHER THIS MORNING IS CALM AND CLEAR.')
 assert a['strict']['follow_all_instructions'] and not b['strict']['follow_all_instructions']
 fs={'key':2026120302,'prompt':'Write at least 2 sentences.','instruction_id_list':['length_constraints:number_sentences'],'kwargs':[{'relation':'at least','num_sentences':2}]}
 sa=ifeval(fs,'First sentence. Second sentence.');sb=ifeval(fs,'Only one sentence.')
 assert sa['strict']['follow_all_instructions'] and not sb['strict']['follow_all_instructions']
 item={'gold':[{'name':'add','arguments':{'x':[2],'y':[3]}}],'abstain':False}
 assert native_tool(item,'<|tool_call_start|>[add(x=2,y=3)]<|tool_call_end|>')['correct']
 assert not native_tool(item,'<|tool_call_start|>[add(x=2,y=4)]<|tool_call_end|>')['correct']
 abst_item={'gold':None,'abstain':True}
 assert native_tool(abst_item,'No matching tool is available.')['correct']
 assert not native_tool(abst_item,'<|tool_call_start|>[add(x=2,y=3)]<|tool_call_end|>')['correct']
 task={'task_id':2026120301,'code':'def add(x,y): return x+y','test_list':['assert add(2,3)==5'],'test':'assert add(-4,9)==5','test_imports':[]}
 good=mbpp(task,'```python\ndef add(x,y): return x+y\n```',allow_weak_isolation=allow_weak_isolation);raw_ok=mbpp(task,'def add(x,y): return x+y',allow_weak_isolation=allow_weak_isolation);bad=mbpp(task,'def add(x,y): return x-y',allow_weak_isolation=allow_weak_isolation)
 assert good['passed'] and good['format_compliant_pass'] and raw_ok['passed'] and not raw_ok['format_compliant_pass'] and not bad['passed']
 escape=mbpp(task,'def add(x,y):\n return open("/etc/passwd").read()',allow_weak_isolation=allow_weak_isolation);assert not escape['passed']
 network=mbpp(task,'import socket\ndef add(x,y):\n return socket.create_connection(("127.0.0.1",80))',allow_weak_isolation=allow_weak_isolation);assert not network['passed']
 loop=mbpp(task,'def add(x,y):\n while True: pass',timeout=1,allow_weak_isolation=allow_weak_isolation);assert loop['timed_out'] or loop['status']=='crash'
 plans=arc_plans(tok,'Which number is larger, 8 or 3?',['8','3']);assert len(plans)==2 and all(min(x.positions)>0 for x in plans)
 return {'official_ifeval_strict_positive_negative':True,'official_ifeval_nltk_sentences_positive_negative':True,'native_tool_call_and_abstain_positive_negative':True,'mbpp_base_plus_and_format':good,'mbpp_raw_noncompliant_distinguished':raw_ok,'mbpp_wrong_rejected':bad['status'],'mbpp_file_read_rejected':escape['status'],'mbpp_network_rejected':network['status'],'mbpp_timeout_rejected':loop['status'],'sandbox_capabilities':mbpp_verifier.capabilities(),'allow_weak_isolation_used':allow_weak_isolation,'arc_protocol_C_positions':True,'bank_access':'NONE; synthetic fixtures only'}
