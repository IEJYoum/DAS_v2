"""Seeded source-blind curation uses the existing viewer command/record pipeline."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_viewer_engine_browser as browsers
from test_viewer_engine_render import fixture
from viewer.pilot import execute,replay,main
from viewer.records import make_record,write_record,load_store,materialize
from viewer.columns import bases
from viewer.browser import run_html
from viewer.render_build import write_runtime


def settings(columns=None):
    return dict(columns=columns or ['Source 0','Source 1','Source 2'],output_column='Reviewed',consensus_column='Consensus',reviewer='human',seed=31,
        presets=[{'labels':['B','X','unlabelled','nan','skip'],'markers':['Red']},{'labels':['T'],'markers':['Green']}],styles={},schema_confirmed=True,padding=1,pixels=96,nuclear_channel='Nuclear')


def source_records(context,count=3):
    values=[{'A_1':'B','A_2':'B','A_3':'T'},{'A_1':'T','A_2':'B','A_3':'T'},{'A_1':'B','A_2':'B','A_3':'X'}]
    return [make_record(context,column='source'+str(i),name='Source '+str(i),scope=['A'],changes=values[min(i,2)],record_id='r_source_'+str(i)) for i in range(count)]


@unittest.skipUnless(browsers.BROWSER,'Chromium required')
class CellReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.bundle,_=fixture(self.root);self.index=self.bundle['index'];self.out=Path(self.bundle['out']);self.store=self.root/'store'
        self.index['scenes']['A']['channels']['Nuclear']=self.index['scenes']['A']['channels']['Red']
        (self.out/'index.json').write_text(json.dumps(self.index))
        self.sources=source_records(self.index['context'])
        for r in self.sources:write_record(self.store,r,self.index['context'])

    def call(self,commands,**kwargs):
        return execute({'contract':'dasv.pilot','version':1,'commands':commands},self.store,bundle=self.out,session_path=self.root/'session.json',
            transcript_path=self.root/'transcript.json',capture_dir=self.root/'captures',browser=browsers.BROWSER,**kwargs)

    def cmd(self,name,args,operation):return {'name':name,'args':args,'operation':operation}

    def start(self,s=None):
        result=self.call([self.cmd('review.start',{'settings':s or settings()},'start')]);self.assertTrue(result['ok'],result);self.assertEqual(result['errors'],[]);return result

    def test_initialization_seeded_batch_submit_save_restore_and_clean_replay(self):
        result=self.start();self.assertEqual(result['commands'][0]['result']['counts'],{'eligible':2,'consensus':1,'multiway':0,'incomplete':0})
        cols=result['saved_state']['columns'];self.assertEqual(next(c for c in cols if c['name']=='Reviewed')['values'],{'A_1':'','A_2':'','A_3':''})
        self.assertEqual(next(c for c in cols if c['name']=='Consensus')['values'],{'A_1':'','A_2':'B','A_3':''})
        result=self.call([self.cmd('review.next',{'count':2},'batch')]);self.assertTrue(result['ok'],result)
        cases=result['commands'][0]['result']['cases'];self.assertEqual(len(cases),2);self.assertTrue(all(c['ready'] for c in cases))
        self.assertNotIn('Source',json.dumps(result['commands'][0]['result']));self.assertNotIn('A_1',json.dumps(cases))
        snapshot=(self.root/'session.json').read_bytes()
        again=self.call([self.cmd('review.next',{'count':2},'batch-again')]);self.assertEqual(again['commands'][0]['result']['cases'],cases)
        choices=[{'presentation_id':cases[0]['presentation_id'],'choice':cases[0]['candidates'][0]}, {'presentation_id':cases[1]['presentation_id'],'choice':'no_call'}]
        result=self.call([self.cmd('review.submit',{'decisions':choices},'votes'),self.cmd('store.save',{},'save')]);self.assertTrue(result['ok'],result)
        retry=self.call([self.cmd('review.submit',{'decisions':choices},'retry-votes')]);self.assertTrue(all(r['duplicate'] for r in retry['commands'][0]['result']['receipts']))
        done=self.call([self.cmd('review.next',{'count':2},'end')]);self.assertEqual(done['commands'][0]['result']['cases'],[])
        checked=replay(self.root/'transcript.json',bundle=self.out,browser=browsers.BROWSER);self.assertEqual(checked['status'],'CLEAN',checked)
        changed=[r for r in load_store(self.store,self.index['context'])['records'] if r['name']=='Reviewed'];self.assertEqual(len(changed),2)
        amended=self.call([self.cmd('review.previous',{},'previous')]);self.assertTrue(amended['ok'],amended)
        self.assertIn('previous_choice',amended['commands'][0]['result']['cases'][0])

    def test_setup_reports_all_presets_and_excludes_multiway_missing_without_placeholder_magic(self):
        s=settings();s['presets']=[]
        bad=self.call([self.cmd('review.start',{'settings':s},'missing')]);self.assertFalse(bad['ok'])
        self.assertIn('B',bad['commands'][0]['error']);self.assertIn('T',bad['commands'][0]['error']);self.assertIn('X',bad['commands'][0]['error'])
        self.assertFalse(bad['snapshot']['pending'])
        for i,r in enumerate(self.sources):
            # New per-source edits make A_1 multiway and A_2 incomplete; placeholder A_3 is real.
            change={'A_1':['B','T','X'][i],'A_2':'' if i==1 else 'B','A_3':'unlabelled' if i!=1 else 'T'}
            self.call([self.cmd('cells.label',{'column':r['name'],'changes':change},'change'+str(i))])
        s=settings();s['presets'][0]['labels']=['unlabelled']
        ok=self.start(s);self.assertEqual(ok['commands'][0]['result']['counts'],{'eligible':1,'consensus':0,'multiway':1,'incomplete':1})

    def test_overlap_no_call_collision_and_schema_confirmation_do_not_stage_outputs(self):
        for label,mutate in [('overlap',lambda s:s['presets'].append({'labels':['B'],'markers':['Green']})),('schema',lambda s:s.update(schema_confirmed=False))]:
            s=settings();mutate(s);result=self.call([self.cmd('review.start',{'settings':s},label)]);self.assertFalse(result['ok'],result);self.assertFalse(result['snapshot']['pending'])
        self.call([self.cmd('cells.label',{'column':'Source 0','changes':{'A_1':'no_call'}},'reserved')])
        result=self.call([self.cmd('review.start',{'settings':settings()},'reserved-start')]);self.assertFalse(result['ok']);self.assertIn('reserved',result['commands'][0]['error'])

    def test_999_columns_and_seed_not_column_count_choose_the_pair(self):
        context=self.index['context']
        for r in source_records(context,999)[3:]:write_record(self.store,r,context)
        s=settings(['Source '+str(i) for i in range(999)]);result=self.start(s)
        self.assertEqual(result['commands'][0]['result']['counts']['eligible'],2)

    def test_previous_defers_next_case_and_skip_removes_the_amended_label(self):
        self.start();batch=self.call([self.cmd('review.next',{'count':1},'first')]);first=batch['commands'][0]['result']['cases'][0]
        self.call([self.cmd('review.submit',{'decisions':[{'presentation_id':first['presentation_id'],'choice':first['candidates'][0]}]},'choose')])
        active=self.call([self.cmd('review.next',{'count':1},'second')])['commands'][0]['result']['cases'][0]
        previous=self.call([self.cmd('review.previous',{},'back')]);self.assertTrue(previous['ok'],previous);amend=previous['commands'][0]['result']['cases'][0]
        task=previous['snapshot']['review'];obs=task['queue'][task['issued'][amend['presentation_id']]['index']]['obs']
        result=self.call([self.cmd('review.submit',{'decisions':[{'presentation_id':amend['presentation_id'],'choice':'skip','skip':True}]},'amend-skip')])
        self.assertTrue(result['ok'],result);self.assertEqual(next(c for c in result['saved_state']['columns'] if c['name']=='Reviewed')['values'][obs],'')
        following=self.call([self.cmd('review.next',{'count':1},'following')]);self.assertEqual(following['commands'][0]['result']['cases'][0]['case_id'],active['case_id'])
        stale=self.call([self.cmd('review.submit',{'decisions':[{'presentation_id':active['presentation_id'],'choice':'no_call'}]},'stale')])
        self.assertEqual(stale['commands'][0]['result']['receipts'][0]['status'],'refused')

    def test_five_channel_union_and_resume_from_saved_outputs_preserve_calls(self):
        self.index['scenes']['A']['channels']={name:self.index['scenes']['A']['channels']['Red'] for name in ['C1','C2','C3','C4','C5','Nuclear']}
        (self.out/'index.json').write_text(json.dumps(self.index))
        s=settings();s['presets']=[{'labels':['B','X'],'markers':['C1','C2','C3']},{'labels':['T'],'markers':['C4','C5']}]
        self.start(s);next_result=self.call([self.cmd('review.next',{'count':2},'five')]);self.assertTrue(next_result['ok'],next_result)
        self.assertTrue(all(c['ready'] for c in next_result['commands'][0]['result']['cases']))
        cases=next_result['commands'][0]['result']['cases'];self.call([self.cmd('review.submit',{'decisions':[{'presentation_id':cases[0]['presentation_id'],'choice':'no_call'}]},'judged'),self.cmd('store.save',{},'persist')])
        (self.root/'session.json').unlink();(self.root/'transcript.json').unlink()
        self.start(s);resumed=self.call([self.cmd('review.next',{'count':2},'resume')]);self.assertEqual(len(resumed['commands'][0]['result']['cases']),1)
        self.assertEqual(resumed['commands'][0]['result']['cases'][0]['case_id'],cases[1]['case_id'])

    def test_blocked_skip_partial_receipts_and_agent_projection(self):
        s=settings();s['presets'][1]['markers']=['Unavailable'];self.start(s)
        result=self.call([self.cmd('review.next',{'count':2},'blocked')]);cases=result['commands'][0]['result']['cases'];self.assertTrue(all(not c['ready'] for c in cases))
        decisions=[{'presentation_id':cases[0]['presentation_id'],'choice':'no_call'},{'presentation_id':cases[1]['presentation_id'],'choice':'skip'}]
        result=self.call([self.cmd('review.submit',{'decisions':decisions},'mixed')]);receipts=result['commands'][0]['result']['receipts']
        self.assertEqual([r['status'] for r in receipts],['refused','accepted']);self.assertTrue(all(v=='' for c in result['saved_state']['columns'] if c['name']=='Reviewed' for v in c['values'].values()))
        request=self.root/'agent.json';request.write_text(json.dumps({'contract':'dasv.pilot','version':1,'commands':[self.cmd('review.next',{},'agent-next')]}))
        stream=io.StringIO()
        with patch('sys.stdout',stream):status=main(['--bundle',str(self.out),'--store',str(self.store),'--session',str(self.root/'session.json'),'--request',str(request),'--out',str(self.root/'agent-out.json'),'--review-agent'])
        self.assertEqual(status,0,stream.getvalue());public=json.loads(stream.getvalue());self.assertNotIn('Source',stream.getvalue());self.assertNotIn('snapshot',public)
        request.write_text(json.dumps({'contract':'dasv.pilot','version':1,'commands':[self.cmd('view.capture',{'panel':'all'},'private-overlay')]}))
        stream=io.StringIO()
        with patch('sys.stdout',stream):status=main(['--bundle',str(self.out),'--store',str(self.store),'--request',str(request),'--out',str(self.root/'refused.json'),'--review-agent'])
        self.assertEqual(status,1);self.assertEqual(json.loads(stream.getvalue())['captures'],{})

    def test_scratch_resume_rejects_changed_mask_mapping(self):
        self.start();case=self.call([self.cmd('review.next',{'capture':False},'before-mask-change')])['commands'][0]['result']['cases'][0]
        self.index['scenes']['A']['labels']=[2,1,3];(self.out/'index.json').write_text(json.dumps(self.index))
        hidden=self.call([self.cmd('review.preview',{'presentation_id':case['presentation_id'],'hidden_markers':['Red']},'changed-mask-hide')])
        self.assertFalse(hidden['ok']);self.assertIn('mapping changed',hidden['commands'][0]['error'])
        self.assertEqual(hidden['snapshot']['review']['issued'][case['presentation_id']]['hidden_markers'],[])
        result=self.call([self.cmd('review.next',{},'changed-mask')]);self.assertFalse(result['ok']);self.assertIn('mapping changed',result['commands'][0]['error'])

    def test_worker_end_to_end_local_grid_and_durable_save_receipt(self):
        self.start();request=self.root/'worker.json';local=self.root/'local';out=self.root/'worker-result.json'
        def worker(commands):
            request.write_text(json.dumps({'contract':'dasv.pilot','version':1,'commands':commands}))
            output=io.StringIO()
            with patch('sys.stdout',output):
                code=main(['--bundle',str(self.out),'--store',str(self.store),'--session',str(self.root/'session.json'),
                    '--transcript',str(self.root/'transcript.json'),'--request',str(request),'--out',str(out),
                    '--review-agent','--local-capture-dir',str(local)])
            self.assertEqual(code,0,output.getvalue());self.assertNotIn('Source',output.getvalue())
            return json.loads(output.getvalue())
        public=worker([self.cmd('review.next',{'count':2},'worker-next')])
        cases=public['commands'][0]['result']['cases'];self.assertEqual(len(cases),2)
        image=Path(public['captures']['worker-next']);self.assertEqual(image.parent,local);self.assertTrue(image.is_file())
        self.assertNotIn('path',public['commands'][0]['result'])
        private=json.loads(out.read_text());self.assertEqual(image.read_bytes(),Path(private['captures']['worker-next']).read_bytes())
        public=worker([self.cmd('review.submit',{'decisions':[{'presentation_id':c['presentation_id'],'choice':'no_call'} for c in cases]},'worker-submit'),
                       self.cmd('store.save',{},'worker-save'),self.cmd('review.next',{'count':2},'worker-following')])
        self.assertEqual([c['name'] for c in public['commands']],['review.submit','store.save','review.next'])
        self.assertEqual(public['commands'][1]['result'],{'status':'written','requested':3,'written':3,'failed':0})
        self.assertEqual(public['commands'][2]['result']['cases'],[])
        self.assertGreaterEqual(public['timings']['store_read_seconds'],0)
        checked=replay(self.root/'transcript.json',bundle=self.out,browser=browsers.BROWSER)
        self.assertEqual(checked['status'],'CLEAN',checked)

    def test_appearance_profile_first_capture_resume_and_replay(self):
        for marker in ('Extra','Shared'):
            self.index['scenes']['A']['channels'][marker]=self.index['scenes']['A']['channels']['Red']
        (self.out/'index.json').write_text(json.dumps(self.index))
        s=settings();s['presets'][0]['markers']=['Shared','Red'];s['presets'][1]['markers']=['Shared','Green']
        self.start(s)
        profile={'base_layers':{'nuclear':False,'target':True,'neighbors':False},'show_shared':True,
                 'extra_markers':['Nuclear','Shared','Red','Green','Extra']}
        first=self.call([self.cmd('review.next',{'count':1,'appearance':profile},'profile')])
        self.assertTrue(first['ok'],first);case=first['commands'][0]['result']['cases'][0]
        self.assertTrue(case['ready'],case);self.assertEqual(case['extra_markers'],['Extra'])
        self.assertTrue(case['show_shared']);self.assertEqual(case['base_layers'],profile['base_layers'])
        self.assertIn('profile',first['captures'])
        decision=self.call([self.cmd('review.submit',{'decisions':[{'presentation_id':case['presentation_id'],'choice':'no_call'}]},'choose'),self.cmd('store.save',{},'save')])
        self.assertTrue(decision['ok'],decision)
        following=self.call([self.cmd('review.next',{'count':1},'following')])
        second=following['commands'][0]['result']['cases'][0]
        self.assertTrue(second['ready'],second);self.assertNotEqual(second['presentation_id'],case['presentation_id'])
        self.assertEqual(second['extra_markers'],['Extra']);self.assertEqual(second['base_layers'],profile['base_layers'])
        preview=self.call([self.cmd('review.preview',{'presentation_id':second['presentation_id'],'extra_markers':[]},'isolate'),self.cmd('review.next',{'count':1},'recapture')])
        self.assertEqual(preview['commands'][1]['result']['cases'][0]['extra_markers'],[])
        checked=replay(self.root/'transcript.json',bundle=self.out,browser=browsers.BROWSER)
        self.assertEqual(checked['status'],'CLEAN',checked)

    def test_appearance_validation_is_atomic_and_missing_requested_scene_channel_blocks(self):
        index=json.loads(json.dumps(self.index));index['scenes']['A']['channels']['Extra']=index['scenes']['A']['channels']['Red']
        index['context']['scenes']['Other']=['Other_1']
        index['scenes']['Other']={**index['scenes']['A'],'labels':[1],'channels':{'AbsentHere':index['scenes']['A']['channels']['Red']}}
        data={'index':index,'records':self.sources,'settings':settings(),'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const index=INPUT.index,engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
check((await engine.do('review.start',{settings:INPUT.settings},{operation:'start'})).ok,'start');
const profile={base_layers:{nuclear:false,target:true,neighbors:false},show_shared:true,extra_markers:['Extra']};
let serial=0;
for(const bad of [{...profile,extra_markers:['Extra','Extra']},{...profile,extra_markers:['typo']},
 {...profile,extra_markers:null},{...profile,show_shared:'true'},{...profile,base_layers:{nuclear:false}},
 {...profile,unknown:1}]){
 const result=await engine.do('review.next',{count:1,appearance:bad},{operation:'bad-'+serial++});
 check(!result.ok,'Invalid appearance accepted');const t=engine.snapshot().review;
 check(t.cursor===0&&!Object.keys(t.issued).length&&!t.appearance&&t.base_layers.nuclear,'Invalid appearance mutated task');
}
const mixed=await engine.do('review.next',{appearance:profile,show_shared:true},{operation:'mixed'});check(!mixed.ok,'Conflicting toggles accepted');
const dry=await engine.do('review.next',{appearance:profile},{operation:'dry',dryRun:true});check(dry.ok&&!engine.snapshot().review.appearance,'Dry run changed appearance');
const blocked=await engine.do('review.next',{count:1,capture:false,appearance:{...profile,extra_markers:['AbsentHere']}},{operation:'blocked'});
check(blocked.ok,'Missing scene channel must be a visible blocked case');const c=blocked.result.cases[0];
check(!c.ready&&c.missing_evidence.includes('AbsentHere')&&JSON.stringify(c.actions)==='["skip"]','Missing requested evidence silently dropped');
const refused=await engine.do('review.submit',{decisions:[{presentation_id:c.presentation_id,choice:'no_call'}]},{operation:'refused'});
check(refused.result.receipts[0].status==='refused','Blocked evidence allowed judgment');
const recovered=await engine.do('review.next',{count:1,capture:false,appearance:profile},{operation:'recover'});
check(recovered.result.cases[0].ready&&recovered.result.cases[0].presentation_id===c.presentation_id,'Profile recovery lost presentation');
await engine.do('review.next',{count:1},{operation:'profile-shot'});
const manual=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
await manual.do('review.start',{settings:INPUT.settings},{operation:'start'});
const issued=await manual.do('review.next',{count:1,capture:false,base_layers:profile.base_layers,show_shared:true},{operation:'manual-next'});
await manual.do('review.preview',{presentation_id:issued.result.cases[0].presentation_id,extra_markers:['Extra']},{operation:'manual-preview'});
await manual.do('review.next',{count:1},{operation:'manual-shot'});
check(engine.captures()['profile-shot']===manual.captures()['manual-shot'],'Profile pixels differ from existing preview path');
output.textContent=JSON.stringify({ok:true});
""")
        self.assertTrue(result['ok'])

    def test_gain_only_styles_and_nuclear_exclusion_are_enforced_by_engine(self):
        for label,mutate,expected in [
            ('color',lambda s:s['styles'].update(Red={'gain':1,'color':'#ffffff'}),'channel style'),
            ('nuclear',lambda s:s['presets'][0].update(markers=['Nuclear']),'white base layer')]:
            s=settings();mutate(s);result=self.call([self.cmd('review.start',{'settings':s},label)])
            self.assertFalse(result['ok'],result);self.assertIn(expected,result['commands'][0]['error']);self.assertFalse(result['snapshot']['pending'])

    def test_shared_markers_excluded_and_colours_follow_side(self):
        s=settings();s['presets'][0]['markers']=['Shared','Red'];s['presets'][1]['markers']=['Shared','Green']
        self.start(s);result=self.call([self.cmd('review.next',{'count':2},'shared')]);self.assertTrue(result['ok'],result)
        for case in result['commands'][0]['result']['cases']:
            self.assertTrue(case['ready'],case)
            self.assertEqual(case['previews'][1],[{'channel':'Red' if case['candidates'][0]!='T' else 'Green','color':'#ff6347','gain':1}])
            self.assertEqual(case['previews'][2],[{'channel':'Red' if case['candidates'][1]!='T' else 'Green','color':'#38bdf8','gain':1}])
            self.assertEqual(case['previews'][0],case['previews'][1]+case['previews'][2])
            self.assertFalse(case['show_shared']);self.assertEqual(case['shared_markers'],['Shared'])
            self.assertEqual(case['absent_markers'],['Shared'])
            self.assertNotIn('Shared',json.dumps(case['previews']))

    def test_context_ownership_both_sides_shared_flags_and_ordinary_regression(self):
        index=json.loads(json.dumps(self.index));index['scenes']['A']['channels']['CD45']=index['scenes']['A']['channels']['Red']
        data={'index':index,'records':self.sources,'settings':settings(),'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const index=INPUT.index,namedSides=new Set();
for(const roles of [[true,false],[false,true],[false,false],[true,true]])for(const show_shared of [false,true]){
 const s=structuredClone(INPUT.settings);s.presets[0].markers=['CD45','Red'];s.presets[1].markers=['CD45','Green'];
 s.presets.forEach((p,i)=>p.context=roles[i]);
 const engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
 const start=await engine.do('review.start',{settings:s},{operation:'start'});check(start.ok,start.error);
 check(start.result.blocked_pairs.length===0,'Context blocked setup');
 const next=await engine.do('review.next',{count:2,capture:false,show_shared},{operation:'next'});check(next.ok,next.error);
 for(const c of next.result.cases){
  check(c.ready,c.missing_evidence);check(!JSON.stringify(c).includes('Source')&&!JSON.stringify(c).includes('A_'),'Source leaked');
  const one=roles[0]!==roles[1];check(JSON.stringify(c.shared_markers)===JSON.stringify(one?[]:['CD45']),'Shared resolver disagreed');
  for(let side=0;side<2;side++){
   const role=roles[c.candidates[side]==='T'?1:0],own=c.candidates[side]==='T'?'Green':'Red',panel=c.previews[side+1];
   const expected=one?(role?[own]:['CD45',own]):(show_shared?[own,'CD45']:[own]);
   check(JSON.stringify(panel.map(s=>s.channel))===JSON.stringify(expected),'Overlap ownership wrong');
   const shared=panel.find(s=>s.channel==='CD45');
   if(shared)check(shared.color===(one?(side?'#38bdf8':'#ff6347'):'#999999'),'Overlap color wrong');
   if(one&&!role)namedSides.add(side);
  }
  check(c.previews[0].filter(s=>s.channel==='CD45').length===(one||show_shared?1:0),'Union duplicated overlap');
 }
}
// An identical fingerprint is usable only when exactly one candidate is context.
for(const both of [false,true]){
 const s=structuredClone(INPUT.settings);s.presets.forEach((p,i)=>{p.markers=['CD45'];p.context=both||i===0;});
 const engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
 const start=await engine.do('review.start',{settings:s},{operation:'start'});check(start.ok,start.error);
 check((start.result.blocked_pairs.length>0)===both,'Setup and rendering use different comparison rules');
 const next=await engine.do('review.next',{capture:false,show_shared:true},{operation:'next'}),c=next.result.cases[0];
 check(c.ready===!both,'Identical fingerprints had wrong readiness');
 check(c.marker_controls.filter(s=>s.role==='candidate').length===1,'Complete configured controls missing');
 check(c.marker_controls.filter(s=>s.role==='extra').every(s=>!s.visible),'Optional channels enabled by default');
}
output.textContent=JSON.stringify({namedSides:[...namedSides].sort()});
""")
        self.assertEqual(result['namedSides'],[0,1])

    def test_context_validation_role_conflicts_and_false_normalization(self):
        data={'index':self.index,'records':self.sources,'settings':settings(),'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const index=INPUT.index,create=()=>DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
for(const value of [undefined,null,0,1,'true',[],{}]){
 const engine=create(),s=structuredClone(INPUT.settings);s.presets[0].context=value;
 const start=await engine.do('review.start',{settings:s},{operation:'bad-context'});
 check(!start.ok&&start.error.includes('context must be boolean'),'Invalid context accepted');
 check(engine.pending().length===0&&!engine.snapshot().review,'Invalid context mutated task');
}
const conflict=create(),s=structuredClone(INPUT.settings);s.presets.push({...s.presets[0],context:true});
const refused=await conflict.do('review.start',{settings:s},{operation:'conflict'});
check(!refused.ok&&refused.error.includes('multiple presets')&&conflict.pending().length===0,'Conflicting roles merged');
const ids=[];
for(const explicit of [false,true]){
 const engine=create(),s=structuredClone(INPUT.settings);if(explicit)s.presets.forEach(p=>p.context=false);
 const before=JSON.stringify(s),start=await engine.do('review.start',{settings:s},{operation:'start'});check(start.ok,start.error);
 check(JSON.stringify(s)===before,'Caller settings mutated');ids.push(start.result.task_id);
 check(engine.snapshot().review.settings.presets.every(p=>!Object.hasOwn(p,'context')),'False context not normalized');
}
check(ids[0]===ids[1],'False context changed task identity');
output.textContent=JSON.stringify({ok:true});
""")
        self.assertTrue(result['ok'])

    def test_marker_controls_stable_colors_current_frame_only_and_nested_display_states(self):
        index=json.loads(json.dumps(self.index))
        for name in ['Extra','Other','Shared']:index['scenes']['A']['channels'][name]=index['scenes']['A']['channels']['Red']
        s=settings();s['presets'][0]['markers']=['Shared','Red','Extra'];s['presets'][1]['markers']=['Shared','Green','Other'];s['styles']={'Extra':{'gain':2}}
        data={'index':index,'records':self.sources,'settings':s,'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const original=DASV.render.create,seen=[];let active=0,peak=0;
DASV.render.create=(...args)=>{const r=original(...args);return {...r,renderPanel:async(spec,styles,highlights)=>{
 active++;peak=Math.max(peak,active);seen.push(structuredClone(spec));await new Promise(resolve=>setTimeout(resolve,1));
 const result=await r.renderPanel(spec,styles,highlights);active--;return result;
}};};
const index=INPUT.index,engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
check((await engine.do('review.start',{settings:INPUT.settings},{operation:'start'})).ok,'start');
const batch=await engine.do('review.next',{count:2,capture:false,show_shared:true},{operation:'batch'});check(batch.ok,batch.error);
const [first,second]=batch.result.cases,pid=first.presentation_id,choice=first.candidates[0],initial=engine.snapshot();
const hidden=[first.marker_controls[0].channel,'Shared'],other=engine.reviewCanvas(second.presentation_id,'no_call');
check(first.marker_controls.length===5&&first.hidden_markers.length===0,'Initial controls incomplete');
check(first.marker_controls.every(s=>s.visible&&Object.keys(s).join(',')==='channel,color,gain,visible,role'&&s.role==='candidate'),'Control contract wrong');
check(!first.marker_controls.some(s=>s.channel==='Nuclear'),'Nuclear mixed into markers');
let before=seen.length;
const hide=await engine.do('review.preview',{presentation_id:pid,choice,hidden_markers:hidden},{operation:'hide'});check(hide.ok,hide.error);
const c=hide.result;
check(seen.length===before+4,'Hide must preflight full assets then render three visible frames');
check(JSON.stringify(seen[before].slots.slice(1))===JSON.stringify(first.previews[0]),'Preflight omitted hidden assets');
check(c.selected===choice&&c.case_id===first.case_id&&c.presentation_id===pid,'Hide changed identity/selection');
check(JSON.stringify(c.marker_controls)===JSON.stringify(first.marker_controls.map(s=>({...s,visible:!hidden.includes(s.channel)}))),'Hide shifted colors/order/gains');
for(let i=0;i<3;i++)check(JSON.stringify(c.previews[i])===JSON.stringify(first.previews[i].filter(s=>!hidden.includes(s.channel))),'Preview not filtered');
check(engine.reviewCanvas(second.presentation_id,'no_call')===other&&engine.snapshot().review.issued[second.presentation_id].ready,'Hide flushed lookahead');
check(JSON.stringify(engine.snapshot().review.settings)===JSON.stringify(initial.review.settings),'Hide changed scientific settings');
check(JSON.stringify(engine.pending())===JSON.stringify(initial.pending),'Hide staged labels');
check(JSON.stringify(c.discriminating_markers)===JSON.stringify(first.discriminating_markers),'Hide changed evidence definition');
before=seen.length;
await engine.do('review.next',{count:2,capture:false},{operation:'cached'});check(seen.length===before,'Hide evicted other frames');
for(const show_shared of [false,true]){
 const toggle=await engine.do('review.preview',{presentation_id:pid,show_shared,base_layers:{nuclear:false,target:false,neighbors:true}},{operation:'shared-'+show_shared});
 check(toggle.ok&&toggle.result.ready,'Display toggle failed');const c=toggle.result;
 check(c.selected===choice&&JSON.stringify(c.hidden_markers)===JSON.stringify(hidden),'Display toggle lost case state');
 check(c.marker_controls.some(s=>s.channel==='Shared')===show_shared,'Gray control ignored show_shared');
 for(const control of c.marker_controls){const old=first.marker_controls.find(s=>s.channel===control.channel);check(control.color===old.color&&control.gain===old.gain,'Toggle shifted styles');}
 check(!engine.snapshot().review.issued[second.presentation_id].ready,'Task-wide appearance no longer invalidates lookahead');
}
const restored=await engine.do('review.preview',{presentation_id:pid,hidden_markers:[]},{operation:'restore'});
check(restored.ok&&restored.result.marker_controls.every(s=>s.visible),'Unhide failed');
check(restored.result.selected===choice&&restored.result.presentation_id===pid,'Unhide changed selection/ID');
check(peak===1,'Nested display changes raced renderer');
output.textContent=JSON.stringify({peak});
""")
        self.assertEqual(result['peak'],1)

    def test_optional_markers_are_green_off_by_default_and_do_not_mutate_review(self):
        index=json.loads(json.dumps(self.index))
        index['scenes']['A']['channels']['Aux']=index['scenes']['A']['channels']['Red']
        s=settings();s['styles']={'Aux':{'gain':2}}
        data={'index':index,'records':self.sources,'settings':s,'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const original=DASV.render.create,seen=[];
DASV.render.create=(...a)=>{const renderer=original(...a);return {...renderer,renderPanel:async(spec,...rest)=>{seen.push(structuredClone(spec));return renderer.renderPanel(spec,...rest);}};};
const index=INPUT.index,engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
check((await engine.do('review.start',{settings:INPUT.settings},{operation:'start'})).ok,'start');
const next=await engine.do('review.next',{count:2,capture:false},{operation:'next'});check(next.ok,next.error);
const [first,second]=next.result.cases,pid=first.presentation_id,choice=first.candidates[0],pending=JSON.stringify(engine.pending()),settings=JSON.stringify(engine.snapshot().review.settings);
const optional=first.marker_controls.find(s=>s.channel==='Aux');
check(optional&&optional.role==='extra'&&!optional.visible&&optional.color==='#22c55e'&&optional.gain===2,'Optional control contract');
check(first.extra_markers.length===0&&seen.every(s=>!s.slots.some(v=>v.channel==='Aux')),'Default preview read an optional channel');
const other=engine.reviewCanvas(second.presentation_id,'no_call'),before=seen.length;
const enabled=await engine.do('review.preview',{presentation_id:pid,choice,extra_markers:['Aux'],hidden_markers:['Red']},{operation:'enable'});check(enabled.ok&&enabled.result.ready,enabled.error||enabled.result?.missing_evidence);
const c=enabled.result;
check(c.presentation_id===pid&&c.case_id===first.case_id&&c.selected===choice,'Extra changed case/selection');
check(c.extra_markers.join(',')==='Aux'&&c.marker_controls.find(s=>s.channel==='Aux').visible,'Extra not selected');
for(const panel of c.previews)check(panel.filter(v=>v.channel==='Aux'&&v.color==='#22c55e'&&v.gain===2).length===1,'Extra missing/duplicated in a preview');
check(seen.length===before+4&&seen[before].slots.some(s=>s.channel==='Red'),'Extra bypassed validation of a hidden required channel');
check(engine.reviewCanvas(second.presentation_id,'no_call')===other&&engine.snapshot().review.issued[second.presentation_id].ready,'Extra invalidated future frame');
check(JSON.stringify(engine.pending())===pending&&JSON.stringify(engine.snapshot().review.settings)===settings,'Extra changed scientific state');
let serial=0;
for(const extra_markers of [undefined,null,{},'Aux',['Aux','Aux'],['Red'],['Green'],['Nuclear'],['Unavailable'],[null],[1]]){
 const before=JSON.stringify(engine.snapshot().review);
 const bad=await engine.do('review.preview',{presentation_id:pid,extra_markers,choice:'no_call',show_shared:true},{operation:'bad-'+serial++});
 check(!bad.ok&&JSON.stringify(engine.snapshot().review)===before,'Invalid optional channel mutated review');
}
const off=await engine.do('review.preview',{presentation_id:pid,extra_markers:[]},{operation:'off'});check(off.ok&&off.result.ready,'Extra off');
check(off.result.previews.every(p=>p.every(s=>s.channel!=='Aux'))&&off.result.selected===choice,'Extra off changed choice or left channel visible');
const reopened=await engine.do('review.previous',{}, {operation:'empty-history'});check(!reopened.ok,'Unexpected review judgment');
output.textContent=JSON.stringify({ok:true});
""")
        self.assertTrue(result['ok'])

    def test_optional_markers_enforce_slot_bound_and_can_be_disabled_to_recover(self):
        index=json.loads(json.dumps(self.index))
        for i in range(14):index['scenes']['A']['channels']['Aux'+str(i)]=index['scenes']['A']['channels']['Red']
        data={'index':index,'records':self.sources,'settings':settings(),'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const index=INPUT.index,engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
check((await engine.do('review.start',{settings:INPUT.settings},{operation:'start'})).ok,'start');
const next=await engine.do('review.next',{capture:false},{operation:'next'}),c=next.result.cases[0];
const extras=c.marker_controls.filter(s=>s.role==='extra').map(s=>s.channel),pending=JSON.stringify(engine.pending());
const full=await engine.do('review.preview',{presentation_id:c.presentation_id,extra_markers:extras},{operation:'overflow'});
check(full.ok&&!full.result.ready&&full.result.missing_evidence.includes('16 visible channel slots'),'Extra slots silently truncated / unbounded');
const refused=await engine.do('review.submit',{decisions:[{presentation_id:c.presentation_id,choice:c.candidates[0]}]},{operation:'blocked-vote'});
check(refused.result.receipts[0].status==='refused'&&JSON.stringify(engine.pending())===pending,'Blocked extra preview allowed judgment');
const hidden=await engine.do('review.preview',{presentation_id:c.presentation_id,hidden_markers:['Red']},{operation:'make-room'});
check(hidden.ok&&hidden.result.ready&&hidden.result.previews[0].length===15,'Hiding a candidate did not free visible-slot capacity');
const recovered=await engine.do('review.preview',{presentation_id:c.presentation_id,extra_markers:[],hidden_markers:[]},{operation:'recover'});
check(recovered.ok&&recovered.result.ready&&recovered.result.extra_markers.length===0,'Extra overflow was not reversible');
output.textContent=JSON.stringify({ok:true});
""")
        self.assertTrue(result['ok'])

    def test_optional_markers_restore_and_replay_cleanly(self):
        self.index['scenes']['A']['channels']['Aux']=self.index['scenes']['A']['channels']['Red']
        (self.out/'index.json').write_text(json.dumps(self.index))
        self.start()
        next_result=self.call([self.cmd('review.next',{'count':2,'capture':False},'batch')])
        first,second=next_result['commands'][0]['result']['cases']
        changed=self.call([self.cmd('review.preview',{'presentation_id':first['presentation_id'],'extra_markers':['Aux']},'extra')])
        self.assertTrue(changed['ok'],changed)
        again=self.call([self.cmd('review.next',{'count':2,'capture':False},'restored')])
        self.assertEqual(again['commands'][0]['result']['cases'][0]['extra_markers'],['Aux'])
        self.assertEqual(again['commands'][0]['result']['cases'][1]['extra_markers'],[])
        checked=replay(self.root/'transcript.json',bundle=self.out,browser=browsers.BROWSER)
        self.assertEqual(checked['status'],'CLEAN',checked)

    def test_hidden_markers_reject_invalid_values_without_any_presentation_mutation(self):
        data={'index':self.index,'records':self.sources,'settings':settings(),'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const index=INPUT.index,engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
check((await engine.do('review.start',{settings:INPUT.settings},{operation:'start'})).ok,'start');
const next=await engine.do('review.next',{capture:false},{operation:'next'}),c=next.result.cases[0],canvas=engine.reviewCanvas(c.presentation_id,'no_call');
let serial=0;
for(const hidden_markers of [undefined,null,false,0,'Red',{},['Red','Red'],['Nuclear'],['red'],[' Red'],['Unavailable'],[null],[1]]){
 const before=engine.snapshot(),args={presentation_id:c.presentation_id,choice:c.candidates[0],show_shared:true,base_layers:{nuclear:false,target:false,neighbors:false},hidden_markers};
 const bad=await engine.do('review.preview',args,{operation:'bad-'+serial++});
 check(!bad.ok,'Invalid hidden markers accepted: '+JSON.stringify(hidden_markers));
 check(JSON.stringify(engine.snapshot().review)===JSON.stringify(before.review),'Invalid hide mutated review');
 check(JSON.stringify(engine.pending())===JSON.stringify(before.pending),'Invalid hide staged labels');
 check(engine.reviewCanvas(c.presentation_id,'no_call')===canvas,'Invalid hide evicted frame');
}
output.textContent=JSON.stringify({ok:true});
""")
        self.assertTrue(result['ok'])

    def test_hidden_missing_required_metadata_and_assets_cannot_enable_judgment(self):
        data={'index':self.index,'records':self.sources,'settings':settings(),'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
for(const asset of [false,true]){
 const index=structuredClone(INPUT.index),s=structuredClone(INPUT.settings);s.presets[0].markers=['Red','Required'];
 if(asset)index.scenes.A.channels.Required={...index.scenes.A.channels.Red,sha256:'0'.repeat(64)};
 const engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
 check((await engine.do('review.start',{settings:s},{operation:'start'})).ok,'start');
 const next=await engine.do('review.next',{capture:false},{operation:'next'}),c=next.result.cases[0];check(!c.ready,'Missing evidence initially ready');
 const hidden=await engine.do('review.preview',{presentation_id:c.presentation_id,hidden_markers:['Red','Required','Green']},{operation:'hide'});
 check(hidden.ok&&!hidden.result.ready&&hidden.result.missing_evidence,'Hiding bypassed unavailable evidence');
 check(hidden.result.previews.every(p=>p.length===0),'Required markers not visually hidden');
 check(JSON.stringify(hidden.result.actions)===JSON.stringify(['skip']),'Hidden missing evidence allowed judgment');
 const submit=await engine.do('review.submit',{decisions:[{presentation_id:c.presentation_id,choice:'no_call'}]},{operation:'judge'});
 check(submit.result.receipts[0].status==='refused','Missing hidden evidence accepted judgment');
}
output.textContent=JSON.stringify({ok:true});
""")
        self.assertTrue(result['ok'])

    def test_hidden_optional_shared_controls_follow_shared_availability_policy(self):
        s=settings();s['presets'][0]['markers']=['Shared','Red'];s['presets'][1]['markers']=['Shared','Green'];self.start(s)
        case=self.call([self.cmd('review.next',{'capture':False},'first')])['commands'][0]['result']['cases'][0]
        pid=case['presentation_id'];self.assertNotIn('Shared',[s['channel'] for s in case['marker_controls']])
        result=self.call([self.cmd('review.preview',{'presentation_id':pid,'hidden_markers':['Shared']},'hide-common')])
        self.assertTrue(result['commands'][0]['result']['ready'])
        result=self.call([self.cmd('review.preview',{'presentation_id':pid,'show_shared':True},'show-common')])
        shown=result['commands'][0]['result'];self.assertFalse(shown['ready']);self.assertIn('Shared',shown['missing_evidence'])
        self.assertIn({'channel':'Shared','color':'#999999','gain':1,'visible':False,'role':'candidate'},shown['marker_controls'])
        self.assertNotIn('Shared',json.dumps(shown['previews']))
        result=self.call([self.cmd('review.preview',{'presentation_id':pid,'show_shared':False},'common-off')])
        self.assertTrue(result['commands'][0]['result']['ready']);self.assertEqual(result['commands'][0]['result']['hidden_markers'],['Shared'])
        checked=replay(self.root/'transcript.json',bundle=self.out,browser=browsers.BROWSER);self.assertEqual(checked['status'],'CLEAN',checked)

    def test_presentation_hides_restore_replay_and_reset_on_previous_and_deferred_fresh_ids(self):
        s=settings();s['presets'][0].update(context=True,markers=['Red','Green'])
        self.start(s);batch=self.call([self.cmd('review.next',{'count':2,'capture':False},'batch')]);first,second=batch['commands'][0]['result']['cases']
        initial=batch['snapshot']['review'];pid=first['presentation_id'];choice=first['candidates'][1]
        commands=[self.cmd('review.preview',{'presentation_id':c['presentation_id'],'choice':choice if c==first else 'no_call','hidden_markers':['Red']},'hide-'+str(i)) for i,c in enumerate([first,second])]
        hidden=self.call(commands);self.assertTrue(hidden['ok'],hidden)
        restored=self.call([self.cmd('review.next',{'count':2},'restored')]);cases=restored['commands'][0]['result']['cases']
        for old,current in zip([first,second],cases):
            self.assertEqual(current['presentation_id'],old['presentation_id']);self.assertEqual(current['case_id'],old['case_id']);self.assertEqual(current['hidden_markers'],['Red'])
        self.assertEqual(cases[0]['selected'],choice);self.assertEqual(restored['snapshot']['review']['settings'],initial['settings'])
        self.assertEqual(restored['snapshot']['pending'],batch['snapshot']['pending'])
        submitted=self.call([self.cmd('review.submit',{'decisions':[{'presentation_id':pid,'choice':choice}]},'submit-hidden'),self.cmd('review.previous',{},'edit')])
        self.assertTrue(submitted['ok'],submitted);amended=submitted['commands'][1]['result']['cases'][0]
        self.assertEqual(amended['case_id'],first['case_id']);self.assertNotEqual(amended['presentation_id'],pid)
        self.assertEqual(amended['hidden_markers'],[]);self.assertTrue(all(s['visible'] for s in amended['marker_controls']));self.assertEqual(amended['previous_choice'],choice)
        following=self.call([self.cmd('review.submit',{'decisions':[{'presentation_id':amended['presentation_id'],'choice':'no_call'}]},'amend'),self.cmd('review.next',{},'deferred')])
        self.assertTrue(following['ok'],following);fresh=following['commands'][1]['result']['cases'][0]
        self.assertEqual(fresh['case_id'],second['case_id']);self.assertNotEqual(fresh['presentation_id'],second['presentation_id'])
        self.assertEqual(fresh['hidden_markers'],[]);self.assertEqual(fresh['selected'],'no_call');self.assertTrue(all(s['visible'] for s in fresh['marker_controls']))
        stale=self.call([self.cmd('review.preview',{'presentation_id':second['presentation_id'],'hidden_markers':['Red']},'stale-hide')])
        self.assertFalse(stale['ok']);self.assertIn('stale presentation',stale['commands'][0]['error'])
        checked=replay(self.root/'transcript.json',bundle=self.out,browser=browsers.BROWSER);self.assertEqual(checked['status'],'CLEAN',checked)

    def test_no_distinguishing_markers_blocks_and_reports_pairs(self):
        s=settings();s['presets'][1]['markers']=['Red']
        started=self.start(s);pairs=started['commands'][0]['result']['blocked_pairs']
        self.assertEqual(sum(p['count'] for p in pairs),2)
        result=self.call([self.cmd('review.next',{'count':2},'identical')]);cases=result['commands'][0]['result']['cases']
        for case in cases:
            self.assertFalse(case['ready']);self.assertIn('No distinguishing markers',case['missing_evidence']);self.assertEqual(case['actions'],['skip'])

    def test_one_side_without_distinguishing_markers_is_ready(self):
        s=settings();s['presets'][1]['markers']=['Red','Green']
        started=self.start(s);pairs=started['commands'][0]['result']['blocked_pairs']
        self.assertEqual(pairs,[])
        result=self.call([self.cmd('review.next',{'count':2},'subset-markers')])
        for case in result['commands'][0]['result']['cases']:
            self.assertTrue(case['ready'],case);self.assertIn([],case['discriminating_markers'])
            self.assertEqual(case['previews'][0],[{'channel':'Green','color':'#ff6347' if case['candidates'][0]=='T' else '#38bdf8','gain':1}])
            self.assertIn([],case['previews'][1:]);self.assertIn('no_call',case['actions'])

    def test_comprehensive_fingerprints_render_shared_once_in_gray_without_using_side_colors(self):
        shared=['S'+str(i) for i in range(5)]
        channels=['L1','L2','L3','R1','R2','R3',*shared,'Nuclear']
        self.index['scenes']['A']['channels']={name:self.index['scenes']['A']['channels']['Red'] for name in channels}
        (self.out/'index.json').write_text(json.dumps(self.index))
        s=settings();s['presets'][0]['markers']=[*shared,'L1','L2','L3'];s['presets'][1]['markers']=[*reversed(shared),'R1','R2','R3'];s['styles']={'S0':{'gain':2}}
        started=self.start(s);self.assertEqual(started['commands'][0]['result']['blocked_pairs'],[])
        result=self.call([self.cmd('review.next',{'count':2,'show_shared':True},'shared-on')])
        for case in result['commands'][0]['result']['cases']:
            self.assertTrue(case['ready'],case);self.assertTrue(case['show_shared']);self.assertEqual(set(case['shared_markers']),set(shared));self.assertEqual(case['absent_markers'],[])
            self.assertEqual([len(p) for p in case['previews']],[11,8,8])
            for preview in case['previews']:
                self.assertEqual(len({slot['channel'] for slot in preview}),len(preview))
                gray=[slot for slot in preview if slot['channel'] in shared]
                self.assertEqual({slot['color'] for slot in gray},{'#999999'})
                self.assertEqual(next(slot['gain'] for slot in gray if slot['channel']=='S0'),2)
            self.assertEqual([slot['color'] for slot in case['previews'][1] if slot['channel'] not in shared],['#ff6347','#ffaf40','#ffe066'])
            self.assertEqual([slot['color'] for slot in case['previews'][2] if slot['channel'] not in shared],['#38bdf8','#818cf8','#2dd4bf'])
        checked=replay(self.root/'transcript.json',bundle=self.out,browser=browsers.BROWSER);self.assertEqual(checked['status'],'CLEAN',checked)

    def test_eight_marker_unlabelled_fingerprint_renders_six_vs_zero_without_truncation(self):
        markers=['PANCK','CD45','SMA','CD3','CD20','CD68','CD163','LYZ']
        self.index['scenes']['A']['channels']={name:self.index['scenes']['A']['channels']['Red'] for name in [*markers,'Nuclear']}
        (self.out/'index.json').write_text(json.dumps(self.index))
        self.call([self.cmd('cells.label',{'column':'Source 0','changes':{'A_1':'unlabelled'}},'unlabelled-source')])
        s=settings(['Source 0','Source 1']);s['presets'][0]['markers']=markers;s['presets'][1]['markers']=['CD3','CD45']
        started=self.start(s);self.assertEqual(started['commands'][0]['result']['blocked_pairs'],[])
        self.assertEqual(started['snapshot']['review']['settings']['presets'][0]['markers'],s['presets'][0]['markers'])
        result=self.call([self.cmd('review.next',{'capture':False},'full-fingerprint')]);case=result['commands'][0]['result']['cases'][0]
        self.assertTrue(case['ready'],case);self.assertIn('unlabelled',case['candidates']);self.assertEqual(case['absent_markers'],[])
        self.assertEqual(sorted(map(len,case['discriminating_markers'])),[0,6])
        self.assertEqual([slot['channel'] for slot in case['previews'][0]],['PANCK','SMA','CD20','CD68','CD163','LYZ'])
        shown=self.call([self.cmd('review.preview',{'presentation_id':case['presentation_id'],'show_shared':True},'all-eight')])['commands'][0]['result']
        self.assertTrue(shown['ready'],shown);self.assertEqual(len(shown['previews'][0]),8)
        self.assertEqual({slot['channel'] for slot in shown['previews'][0]},set(markers))
        self.assertEqual({slot['color'] for slot in shown['previews'][0] if slot['channel'] in ['CD3','CD45']},{'#999999'})
        checked=replay(self.root/'transcript.json',bundle=self.out,browser=browsers.BROWSER);self.assertEqual(checked['status'],'CLEAN',checked)

    def test_extended_side_colors_are_deterministic_through_fifteen_and_total_bound_still_blocks(self):
        markers=['M'+str(i) for i in range(16)]
        index=json.loads(json.dumps(self.index));index['scenes']['A']['channels']={name:index['scenes']['A']['channels']['Red'] for name in [*markers,'Shared','Nuclear']}
        data={'index':index,'records':self.sources,'settings':settings(),'markers':markers,'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const index=INPUT.index,colors=[[],[]];
for(const side of [0,1])for(let count=4;count<=16;count++){
 const s=structuredClone(INPUT.settings),markers=INPUT.markers.slice(0,count);
 s.presets[0].markers=side?['Shared']:['Shared',...markers];
 s.presets[1].markers=side?['Shared',...markers]:['Shared'];
 const engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
 const start=await engine.do('review.start',{settings:s},{operation:'start'});check(start.ok,start.error);
 check(start.result.blocked_pairs.length===0,'Per-side cap retained');
 const next=await engine.do('review.next',{count:2,capture:false},{operation:'next'});check(next.ok,next.error);
 for(const c of next.result.cases){
  const slots=c.previews[0],actualSide=c.candidates.indexOf(side?'T':c.candidates.find(l=>l!=='T'));
  check(slots.length===count,'Fingerprint truncated');
  check(JSON.stringify(slots.map(s=>s.channel))===JSON.stringify(markers),'Marker order changed');
  check(slots.every(s=>/^#[0-9a-f]{6}$/.test(s.color)&&s.color!=='#999999'),'Invalid or neutral side color');
  check(new Set(slots.map(s=>s.color)).size===count,'Side colors repeat');
  if(count<=15){
   check(c.ready,c.missing_evidence);
   const palette=slots.map(s=>s.color);
   const overlap=Math.min(palette.length,colors[actualSide].length);
   check(JSON.stringify(palette.slice(0,overlap))===JSON.stringify(colors[actualSide].slice(0,overlap)),'Palette not deterministic');
   colors[actualSide]=palette;
  }else{
   check(!c.ready&&c.missing_evidence.includes('16 total channel slots (17)'),'Global bound not enforced');
   check(JSON.stringify(c.actions)===JSON.stringify(['skip']),'Overflow allowed judgment');
   const hidden=await engine.do('review.preview',{presentation_id:c.presentation_id,hidden_markers:markers,base_layers:{nuclear:true,target:true,neighbors:true}},{operation:'hide-overflow-'+c.case_id});
   check(hidden.ok&&!hidden.result.ready&&hidden.result.missing_evidence.includes('16 total channel slots (17)'),'Visibility bypassed full configured slot guard');
   check(hidden.result.previews.every(p=>p.length===0)&&hidden.result.marker_controls.length===16,'Overflow controls truncated');
   const off=await engine.do('review.preview',{presentation_id:c.presentation_id,base_layers:{nuclear:false,target:true,neighbors:true}},{operation:'off-'+c.case_id});
   check(off.ok&&off.result.ready,'Exactly sixteen slots should render with nuclear off');
  }
 }
}
output.textContent=JSON.stringify({colors});
""")
        self.assertEqual([len(colors) for colors in result['colors']],[15,15])
        self.assertEqual(result['colors'][0][:3],['#ff6347','#ffaf40','#ffe066'])
        self.assertEqual(result['colors'][1][:3],['#38bdf8','#818cf8','#2dd4bf'])

    def test_missing_required_exclusive_channel_is_not_silently_dropped(self):
        s=settings();s['presets'][0]['markers']=['Red','CD8'];self.start(s)
        result=self.call([self.cmd('review.next',{'count':2},'missing-exclusive')])
        for case in result['commands'][0]['result']['cases']:
            self.assertFalse(case['ready']);self.assertIn('Unavailable channels: CD8',case['missing_evidence'])
            self.assertEqual(case['absent_markers'],['CD8']);self.assertIn('CD8',[slot['channel'] for slot in case['previews'][0]])

    def test_missing_shared_channel_only_blocks_when_shown_and_toggles_preserve_selection(self):
        s=settings();s['presets'][0]['markers']=['Shared','Red'];s['presets'][1]['markers']=['Shared','Green'];self.start(s)
        result=self.call([self.cmd('review.next',{'count':2},'hidden-shared')]);first,second=result['commands'][0]['result']['cases']
        self.assertTrue(first['ready']);self.assertTrue(second['ready'])
        pid=first['presentation_id'];choice=first['candidates'][0]
        result=self.call([self.cmd('review.preview',{'presentation_id':pid,'choice':choice,'show_shared':True},'show-missing-shared'),
            self.cmd('review.submit',{'decisions':[{'presentation_id':second['presentation_id'],'choice':'no_call'}]},'stale-shared')])
        current=result['commands'][0]['result'];self.assertFalse(current['ready']);self.assertEqual(current['selected'],choice)
        self.assertEqual(current['presentation_id'],pid);self.assertEqual(current['case_id'],first['case_id']);self.assertIn('Shared',current['missing_evidence'])
        self.assertEqual(result['commands'][1]['result']['receipts'][0]['status'],'refused');self.assertEqual(result['snapshot']['review']['history'],[])
        result=self.call([self.cmd('review.next',{'count':2,'show_shared':False},'hide-shared')])
        cases=result['commands'][0]['result']['cases'];self.assertEqual([c['presentation_id'] for c in cases],[pid,second['presentation_id']])
        self.assertTrue(all(c['ready'] for c in cases));self.assertEqual(cases[0]['selected'],choice)
        self.assertEqual(cases[0]['base_layers'],first['base_layers'])
        checked=replay(self.root/'transcript.json',bundle=self.out,browser=browsers.BROWSER);self.assertEqual(checked['status'],'CLEAN',checked)

    def test_shared_on_reports_total_slot_bound_and_recovers_when_hidden(self):
        shared=['S'+str(i) for i in range(10)]
        channels=['L1','L2','L3','R1','R2','R3',*shared,'Nuclear']
        self.index['scenes']['A']['channels']={name:self.index['scenes']['A']['channels']['Red'] for name in channels}
        (self.out/'index.json').write_text(json.dumps(self.index))
        s=settings();s['presets'][0]['markers']=[*shared,'L1','L2','L3'];s['presets'][1]['markers']=[*shared,'R1','R2','R3'];self.start(s)
        result=self.call([self.cmd('review.next',{'show_shared':True},'too-many-shared')]);case=result['commands'][0]['result']['cases'][0]
        self.assertFalse(case['ready']);self.assertIn('16 total channel slots (17)',case['missing_evidence']);self.assertIn('show_shared',case['missing_evidence'])
        self.assertEqual(len(case['previews'][0]),16);self.assertEqual(len(case['shared_markers']),10)
        result=self.call([self.cmd('review.preview',{'presentation_id':case['presentation_id'],'base_layers':{'nuclear':False,'target':True,'neighbors':True}},'exactly-sixteen')])
        self.assertTrue(result['commands'][0]['result']['ready'],result)
        result=self.call([self.cmd('review.next',{'show_shared':False},'under-bound')]);self.assertTrue(result['commands'][0]['result']['cases'][0]['ready'])

    def test_display_flags_require_boolean_and_base_layers_remain_full(self):
        self.start();case=self.call([self.cmd('review.next',{},'flag-first')])['commands'][0]['result']['cases'][0]
        for i,args in enumerate([{'show_shared':None},{'show_shared':1},{'show_shared':'false'},{'base_layers':{'nuclear':False}},{'base_layers':{'nuclear':False,'target':True,'neighbors':0}}]):
            for command in ['review.next','review.preview']:
                payload={**args,**({'presentation_id':case['presentation_id']} if command=='review.preview' else {})}
                result=self.call([self.cmd(command,payload,'bad-flag-'+str(i)+'-'+command.replace('.','-'))])
                self.assertFalse(result['ok'],result);self.assertEqual(result['snapshot']['review']['base_layers'],case['base_layers']);self.assertFalse(result['snapshot']['review']['show_shared'])

    def test_settings_show_shared_true_applies_to_first_next_and_runtime_can_override(self):
        self.index['scenes']['A']['channels']['Shared']=self.index['scenes']['A']['channels']['Red']
        (self.out/'index.json').write_text(json.dumps(self.index))
        s=settings();s['show_shared']=True;s['presets'][0]['markers']=['Shared','Red'];s['presets'][1]['markers']=['Shared','Green']
        started=self.start(s);self.assertTrue(started['snapshot']['review']['show_shared'])
        result=self.call([self.cmd('review.next',{'count':2,'capture':False},'configured-shared')])
        for case in result['commands'][0]['result']['cases']:
            self.assertTrue(case['ready'],case);self.assertTrue(case['show_shared'])
            for preview in case['previews']:
                self.assertEqual([slot for slot in preview if slot['channel']=='Shared'],[{'channel':'Shared','color':'#999999','gain':1}])
        result=self.call([self.cmd('review.next',{'count':2,'capture':False,'show_shared':False},'override-shared')])
        for case in result['commands'][0]['result']['cases']:
            self.assertTrue(case['ready'],case);self.assertFalse(case['show_shared']);self.assertNotIn('Shared',json.dumps(case['previews']))
        self.assertTrue(result['snapshot']['review']['settings']['show_shared'])

    def test_settings_show_shared_rejects_non_booleans_without_staging_outputs(self):
        data={'index':self.index,'records':self.sources,'settings':settings(),'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const index=INPUT.index;
for(const show_shared of [undefined,null,0,1,'false',[],{}]){
 const engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
 const start=await engine.do('review.start',{settings:{...INPUT.settings,show_shared}},{operation:'invalid-start'});
 check(!start.ok&&start.error.includes('show_shared must be boolean'),'Invalid settings.show_shared accepted');
 check(engine.pending().length===0&&!engine.snapshot().review,'Invalid settings staged a task/output');
}
output.textContent=JSON.stringify({ok:true});
""")
        self.assertTrue(result['ok'])

    def test_base_toggles_preserve_case_selection_and_replay(self):
        self.start();result=self.call([self.cmd('review.next',{'count':1},'layers-first')]);case=result['commands'][0]['result']['cases'][0]
        pid=case['presentation_id'];choice=case['candidates'][0]
        self.call([self.cmd('review.preview',{'presentation_id':pid,'choice':choice},'select')])
        for i,key in enumerate(['nuclear','target','neighbors']):
            flags={'nuclear':True,'target':True,'neighbors':True};flags[key]=False
            result=self.call([self.cmd('review.preview',{'presentation_id':pid,'base_layers':flags},'toggle'+str(i)),self.cmd('review.next',{'base_layers':flags},'recapture'+str(i))])
            self.assertTrue(result['ok'],result);updated=result['commands'][0]['result']
            self.assertEqual(updated['presentation_id'],pid);self.assertEqual(updated['case_id'],case['case_id']);self.assertEqual(updated['selected'],choice)
            self.assertEqual(updated['base_layers'],flags);self.assertEqual(updated['nuclear_channel'],'Nuclear')
            self.assertEqual(result['snapshot']['review']['history'],[])
        checked=replay(self.root/'transcript.json',bundle=self.out,browser=browsers.BROWSER);self.assertEqual(checked['status'],'CLEAN',checked)

    def test_renderer_slot_bound(self):
        result=browsers.BrowserCoreTests().probe(self.index,r"""
const r=DASV.render.create(INPUT.context,INPUT.scenes);
const panel={id:'p',scene:'A',region:[0,0,4,4],size:[96,96],slots:Array.from({length:16},()=>({channel:null,color:'#ffffff',gain:1})),overlay:null,highlight:null};
r.validate(panel);let message='';try{r.validate({...panel,slots:[...panel.slots,panel.slots[0]]});}catch(e){message=e.message;}
output.textContent=JSON.stringify({message});
""")
        self.assertIn('at most 16',result['message'])

    def test_layer_changes_invalidate_other_issued_evidence_until_rerendered(self):
        self.start();batch=self.call([self.cmd('review.next',{'count':2},'two-cases')]);first,second=batch['commands'][0]['result']['cases']
        result=self.call([self.cmd('review.preview',{'presentation_id':first['presentation_id'],'base_layers':{'nuclear':False,'target':True,'neighbors':True}},'toggle-batch'),
            self.cmd('review.submit',{'decisions':[{'presentation_id':second['presentation_id'],'choice':'no_call'}]},'stale-evidence')])
        self.assertTrue(result['ok'],result);receipt=result['commands'][1]['result']['receipts'][0]
        self.assertEqual(receipt['status'],'refused');self.assertIn('not ready',receipt['reason'])
        result=self.call([self.cmd('review.next',{'count':2},'refresh-batch')]);self.assertTrue(all(c['ready'] for c in result['commands'][0]['result']['cases']))
        self.assertEqual([c['presentation_id'] for c in result['commands'][0]['result']['cases']],[first['presentation_id'],second['presentation_id']])

    def test_preview_refuses_changed_source_revisions(self):
        self.start();batch=self.call([self.cmd('review.next',{},'before-edit')]);case=batch['commands'][0]['result']['cases'][0]
        result=self.call([self.cmd('cells.label',{'column':'Source 0','changes':{'A_1':'new'}},'source-edit'),
            self.cmd('review.preview',{'presentation_id':case['presentation_id'],'choice':'no_call','hidden_markers':['Red']},'stale-preview')])
        self.assertFalse(result['ok']);self.assertIn('inputs changed',result['commands'][-1]['error'])
        self.assertEqual(result['snapshot']['review']['issued'][case['presentation_id']]['hidden_markers'],[])

    def test_column_order_and_aliases_canonicalize_before_task_hash_without_adopting_old_outputs(self):
        data={'index':self.index,'records':self.sources,'settings':settings(),'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const index=INPUT.index,create=records=>DASV.createSession(index.context,{records,scenes:index.scenes,columnRoot:INPUT.base});
const first=create(INPUT.records),second=create(INPUT.records.slice().reverse()),third=create(INPUT.records);
const s=structuredClone(INPUT.settings),reverse={...s,columns:s.columns.slice().reverse()},ids={...s,columns:['source2','source0','source1']};
const starts=[];for(const [engine,settings] of [[first,s],[second,reverse],[third,ids]]){
 const start=await engine.do('review.start',{settings},{operation:'start'});check(start.ok,start.error);starts.push(start.result);
}
check((await first.do('review.start',{settings:reverse},{operation:'reordered-start'})).ok,'Reordered active task rejected');
const a=first.snapshot().review,b=second.snapshot().review,c=third.snapshot().review;
check(a.id===b.id&&a.id===c.id,'Order/alias changed task ID');
check(JSON.stringify(a.queue)===JSON.stringify(b.queue)&&JSON.stringify(a.queue)===JSON.stringify(c.queue),'Order changed presentations');
check(JSON.stringify(a.sources)===JSON.stringify(b.sources),'Order changed resolved inputs');
check(JSON.stringify(a.settings.columns)===JSON.stringify(['source0','source1','source2']),'Settings not canonical stable IDs');
check(JSON.stringify(s)===JSON.stringify(INPUT.settings),'Caller settings mutated');
const oldRefs=reverse.columns.map(name=>{const i=INPUT.settings.columns.indexOf(name);return {column:'source'+i,revision:INPUT.records[i].id};});
const ordered=x=>Array.isArray(x)?x.map(ordered):x!==null&&typeof x==='object'?Object.fromEntries(Object.keys(x).sort(DASV.contracts.compare).map(k=>[k,ordered(x[k])])):x;
const oldId=(await DASV.files.hash(JSON.stringify(ordered([a.input_hash,oldRefs,reverse])))).slice(0,32);
check(oldId!==a.id,'Legacy task was not distinct');
const oldOutputs=first.pending().map(r=>({...r,by:'cell-review:'+oldId+':seed='+s.seed+':'+s.reviewer}));
const records=[...INPUT.records,...oldOutputs],before=JSON.stringify(records),legacy=create(records);
const refused=await legacy.do('review.start',{settings:s},{operation:'fresh-start'});
check(!refused.ok&&refused.error.includes('another task'),'Adopted differently owned old outputs');
check(legacy.pending().length===0&&JSON.stringify(records)===before,'Rewrote existing records');
output.textContent=JSON.stringify({starts,columns:a.settings.columns,sources:a.sources});
""")
        self.assertEqual(len({s['task_id'] for s in result['starts']}),1)
        self.assertEqual(result['columns'],['source0','source1','source2'])

    def test_recorded_refill_caches_frames_and_serializes_toggles_without_renderer_overlap(self):
        index=json.loads(json.dumps(self.index));index['scenes']['A']['channels']['Shared']=index['scenes']['A']['channels']['Red']
        s=settings();s['presets'][0]['markers']=['Shared','Red'];s['presets'][1]['markers']=['Shared','Green']
        records=json.loads(json.dumps(self.sources));records[0]['changes']['A_2']='T'
        data={'index':index,'records':records,'settings':s,'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const original=DASV.render.create,seen=[];let active=0,peak=0;
DASV.render.create=(...args)=>{const r=original(...args);return {...r,renderPanel:async spec=>{
 active++;peak=Math.max(peak,active);seen.push(structuredClone(spec));await new Promise(resolve=>setTimeout(resolve,2));
 const canvas=document.createElement('canvas');canvas.dataset.shared=String(spec.slots.some(s=>s.channel==='Shared'));active--;return {canvas};
}};};
const index=INPUT.index,engine=DASV.createSession(index.context,{records:INPUT.records,scenes:index.scenes,columnRoot:INPUT.base});
check((await engine.do('review.start',{settings:INPUT.settings},{operation:'start'})).ok,'start');
const first=await engine.do('review.next',{count:1,capture:false},{operation:'first'});check(first.ok,first.error);
const c=first.result.cases[0],queue=JSON.stringify(engine.snapshot().review.queue);
check(seen.length===3,'First case not exactly three renders');
await engine.do('review.preview',{presentation_id:c.presentation_id,choice:c.candidates[0]},{operation:'select'});
check(seen.length===3,'Selection rerendered frames');
const refill=await engine.do('review.next',{count:3,capture:false},{operation:'refill'});check(refill.ok,refill.error);
check(refill.result.cases.length===3&&refill.result.cases[0].presentation_id===c.presentation_id,'Refill replaced current case');
check(refill.result.cases[0].selected===c.candidates[0]&&seen.length===9,'Refill lost selection or rerendered current case');
check(engine.snapshot().review.history.length===0&&JSON.stringify(engine.snapshot().review.queue)===queue,'Refill judged/reordered');
const before=seen.length;
await engine.do('review.next',{count:3,capture:false},{operation:'cached-refill'});check(seen.length===before,'Issued frames were not cached');
const [on,off]=await Promise.all([
 engine.do('review.preview',{presentation_id:c.presentation_id,show_shared:true},{operation:'on'}),
 engine.do('review.preview',{presentation_id:c.presentation_id,show_shared:false},{operation:'off'})
]);
check(on.ok&&off.ok&&on.result.ready&&off.result.ready,'Toggle failed');
check(on.result.show_shared&&!off.result.show_shared,'Toggle order incorrect');
check(engine.reviewCanvas(c.presentation_id,c.candidates[0]).dataset.shared==='false','Old flags published into current frames');
check(engine.snapshot().review.issued[refill.result.cases[1].presentation_id].ready===false,'Other issued evidence was not invalidated');
check(peak===1,'Concurrent rendering with shared review cache ID');
const onSpecs=seen.slice(before,before+3);for(const spec of onSpecs){
 check(spec.slots.filter(s=>s.channel==='Shared').length===1,'Shared channel duplicated/absent');
 check(spec.slots.find(s=>s.channel==='Shared').color==='#999999','Shared color not neutral');
}
const last=await engine.do('review.next',{count:3,capture:false},{operation:'refresh'});check(last.ok&&last.result.cases.every(c=>c.ready),'Refresh failed');
const submitted=await engine.do('review.submit',{decisions:[{presentation_id:c.presentation_id,choice:'no_call'}]},{operation:'submit'});check(submitted.ok,'submit');
const following=await engine.do('review.next',{count:3,capture:false},{operation:'following'});
check(following.ok&&following.result.cases.length===2,'Advance/refill dropped issued cases');
check(following.result.cases[0].presentation_id===refill.result.cases[1].presentation_id,'Advance reordered issued cases');
const history=engine.read().history.map(r=>r.name);
check(history.filter(name=>name==='review.next').length===5,'Refills not recorded');
output.textContent=JSON.stringify({peak,renders:seen.length,history});
""")
        self.assertEqual(result['peak'],1)

    def test_base_layers_reach_shared_renderer_as_white_nuclear_and_separate_outlines(self):
        data={'index':self.index,'records':self.sources,'settings':settings(),'base':self.out.as_uri()+'/'}
        result=browsers.BrowserCoreTests().probe(data,r"""
const original=DASV.render.create,seen=[];
DASV.render.create=(...args)=>{const r=original(...args);return {...r,renderPanel:async(spec,styles,highlights)=>{
seen.push({spec,highlights});return {canvas:document.createElement('canvas')};}};};
const index=INPUT.index,engine=DASV.createSession(index.context,{records:INPUT.records,columns:index.columns||[],scenes:index.scenes,columnRoot:INPUT.base});
check((await engine.do('review.start',{settings:INPUT.settings},{operation:'start'})).ok,'start');
const batch=await engine.do('review.next',{capture:false},{operation:'next'});check(batch.ok,batch.error);
const c=batch.result.cases[0];check(c.ready,c.missing_evidence);const normal=seen.slice();seen.length=0;
check((await engine.do('review.preview',{presentation_id:c.presentation_id,base_layers:{nuclear:false,target:false,neighbors:false}},{operation:'off'})).ok,'toggle');
output.textContent=JSON.stringify({normal,off:seen});
""")
        self.assertEqual(len(result['normal']),3);self.assertEqual(len(result['off']),3)
        for normal,off in zip(result['normal'],result['off']):
            self.assertEqual(normal['spec']['slots'][0],{'channel':'Nuclear','color':'#ffffff','gain':1})
            self.assertEqual([s['selection'] for s in normal['spec']['highlight']],['neighbors','target'])
            self.assertEqual([s['style'] for s in normal['spec']['highlight']],['outline','outline'])
            self.assertEqual([s['color'] for s in normal['spec']['highlight']],['#666666','#ffffff'])
            target=normal['highlights'][1][0]['label'];self.assertNotIn(target,[s['label'] for s in normal['highlights'][0]])
            self.assertNotIn('Nuclear',[s['channel'] for s in off['spec']['slots']]);self.assertIsNone(off['spec']['highlight']);self.assertEqual(off['highlights'],[])

    def test_forked_outputs_cannot_silently_pick_one_alias(self):
        started=self.start();root=next(r for r in started['snapshot']['pending'] if r['name']=='Reviewed')
        self.call([self.cmd('cells.label',{'column':'Reviewed','changes':{'A_1':'B'}},'first-branch')])
        fork={'column':root['column'],'name':root['name'],'parent':root['id'],'value_type':'text','scope':['A'],'changes':{'A_3':'T'}}
        result=self.call([self.cmd('cells.patch',fork,'fork-output'),self.cmd('review.next',{},'no-alias-guess')]);self.assertFalse(result['ok']);self.assertIn('forked',result['commands'][-1]['error'])

    def test_human_keyboard_hover_and_held_enter_use_the_same_commands(self):
        from test_viewer_engine_apps import HELPERS
        index=self.index;index['project']={'root':str(self.root),'annotation_store':str(self.store),'project_id':'test','config_file':'project_config.txt','store_relative':'store','mailbox_relative':'mail'}
        write_runtime(self.out,index)
        html=(self.out/'cell_review.html').read_text()
        # The app receives prepared source records and a tiny in-memory publisher, not a disk grant.
        bootstrap='<script>window.DASV_LAUNCH='+json.dumps({'records':self.sources,'review_settings':settings()})+';DASV.folder.create=()=>({publish:async records=>{if(window.FAIL_SAVE)throw new Error("offline");return {status:"written",ids:records.map(r=>r.id)};},read:async()=>({records:[],errors:[],pending:[]}),name:()=>"test"});</script>'
        html=html.replace('<script src="cell_review.js">',bootstrap+'<script src="cell_review.js">')
        harness='<script>'+HELPERS+'</script>'+r"""<script>(async()=>{const out=document.createElement('pre');out.id='REVIEW_TEST';document.body.append(out);
 try{await wait(()=>window.DASV_REVIEW_APP);const app=DASV_REVIEW_APP;await app.start(DASV_LAUNCH.review_settings);
 const id=app.observation().presentation_id;document.dispatchEvent(new KeyboardEvent('keydown',{key:'a',bubbles:true}));
 check(JSON.parse(document.getElementById('DASV_CELL_REVIEW_STATE').textContent).selected===0,'A did not move cursor');
 document.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',repeat:true,bubbles:true}));await new Promise(r=>setTimeout(r,20));check(app.observation().presentation_id===id,'Held Enter submitted');
 const right=document.querySelector('[data-side="2"]');right.dispatchEvent(new PointerEvent('pointermove',{clientX:20,clientY:10}));
 check(JSON.parse(document.getElementById('DASV_CELL_REVIEW_STATE').textContent).selected===2,'Hover did not select right');
 window.FAIL_SAVE=true;await app.submit('no_call');check(app.observation().presentation_id===id,'Failed save advanced');check(DASV_SESSION.pending().length===1,'Failed save lost work');
 window.FAIL_SAVE=false;document.getElementById('save').click();await wait(()=>app.observation().presentation_id!==id);
 const s=JSON.parse(document.getElementById('DASV_CELL_REVIEW_STATE').textContent);check(s.selected===1,'New case not neutral');
 right.dispatchEvent(new PointerEvent('pointermove',{clientX:20,clientY:10}));check(JSON.parse(document.getElementById('DASV_CELL_REVIEW_STATE').textContent).selected===1,'Stationary pointer overrode neutral');
 const active=app.observation().presentation_id;right.dispatchEvent(new PointerEvent('pointerdown',{detail:2}));right.dispatchEvent(new MouseEvent('click',{detail:2}));await new Promise(r=>setTimeout(r,20));check(app.observation().presentation_id===active,'Double click labelled next case');
 out.textContent=JSON.stringify({ok:true,state:s});}catch(e){out.textContent=JSON.stringify({error:e.message});}})();</script>"""
        page=self.out/'human_test.html';page.write_text(html.replace('</body>',harness+'</body>'),encoding='utf-8')
        result=run_html(page,'REVIEW_TEST',browser=browsers.BROWSER,timeout=90);self.assertTrue(result.get('ok'),result)
