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
        self.start();self.index['scenes']['A']['labels']=[2,1,3];(self.out/'index.json').write_text(json.dumps(self.index))
        result=self.call([self.cmd('review.next',{},'changed-mask')]);self.assertFalse(result['ok']);self.assertIn('mapping changed',result['commands'][0]['error'])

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
            self.cmd('review.preview',{'presentation_id':case['presentation_id'],'choice':'no_call'},'stale-preview')])
        self.assertFalse(result['ok']);self.assertIn('inputs changed',result['commands'][-1]['error'])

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
