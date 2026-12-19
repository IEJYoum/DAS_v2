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
        presets=[{'labels':['B','X','unlabelled','nan','skip'],'markers':['Red']},{'labels':['T'],'markers':['Green']}],styles={},schema_confirmed=True,padding=1,pixels=96)


def source_records(context,count=3):
    values=[{'A_1':'B','A_2':'B','A_3':'T'},{'A_1':'T','A_2':'B','A_3':'T'},{'A_1':'B','A_2':'B','A_3':'X'}]
    return [make_record(context,column='source'+str(i),name='Source '+str(i),scope=['A'],changes=values[min(i,2)],record_id='r_source_'+str(i)) for i in range(count)]


@unittest.skipUnless(browsers.BROWSER,'Chromium required')
class CellReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.bundle,_=fixture(self.root);self.index=self.bundle['index'];self.out=Path(self.bundle['out']);self.store=self.root/'store'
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
        ok=self.start();self.assertEqual(ok['commands'][0]['result']['counts'],{'eligible':1,'consensus':0,'multiway':1,'incomplete':1})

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
        self.index['scenes']['A']['channels']={name:self.index['scenes']['A']['channels']['Red'] for name in ['C1','C2','C3','C4','C5']}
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
        self.start();self.index['scenes']['A']['labels']=[2,1,3];(self.out/'index.json').write_text(json.dumps(self.index))
        result=self.call([self.cmd('review.next',{},'changed-mask')]);self.assertFalse(result['ok']);self.assertIn('mapping changed',result['commands'][0]['error'])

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
