"""Human review layers and real-page smoke must not publish preview judgments."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_viewer_engine_browser as browsers
from test_viewer_engine_apps import HELPERS
from test_viewer_engine_render import fixture
from viewer import app_pilot
from viewer.browser import run_html
from viewer.records import make_record, write_record
from viewer.render_build import write_runtime


GATED_LOOKAHEAD = r"""
let releaseTopup=null,holdTopup=true,activeTopups=0,maxTopups=0;
const reviewEvents=[],batches=[],originalDo=DASV_SESSION.do;
DASV_SESSION.do=async(name,args,options)=>{
 reviewEvents.push({name,args:structuredClone(args)});
 if(name!=='review.next'||args.count!==3)return originalDo(name,args,options);
 activeTopups++;maxTopups=Math.max(maxTopups,activeTopups);
 try{
  if(holdTopup){holdTopup=false;await new Promise(resolve=>{releaseTopup=()=>{releaseTopup=null;resolve();};});}
  const result=await originalDo(name,args,options);if(result.ok)batches.push(result.result.cases.map(c=>c.presentation_id));return result;
 }finally{activeTopups--;}
};
"""


class ReviewPreviewArgumentsTests(unittest.TestCase):
    def test_preview_is_cell_review_only_before_any_project_or_output_access(self):
        with patch.object(app_pilot, 'project_locations') as locations:
            with self.assertRaisesRegex(ValueError, 'only supported by cell_review'):
                app_pilot.capture_app('unused', 'main', launch={'review_preview': True}, out='unused')
            locations.assert_not_called()
        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit) as error:
            app_pilot.main(['--project', 'unused', '--app', 'roi', '--review-preview'])
        self.assertEqual(error.exception.code, 2)

    def test_cli_forwards_read_only_launch_and_reports_counts(self):
        receipt = dict(ok=True, review_preview=True, read_only=True, counts={'eligible': 2},
                       case_count=2, ready_count=2, blocked_count=0, judgments_published=0)
        output = io.StringIO()
        with patch.object(app_pilot, 'capture_app', return_value=receipt) as capture, patch('sys.stdout', output):
            status = app_pilot.main(['--project', 'P', '--app', 'cell_review', '--review-preview', '--out', 'scratch'])
        self.assertEqual(status, 0)
        self.assertEqual(capture.call_args.kwargs['launch'], {'review_preview': True})
        self.assertEqual(json.loads(output.getvalue())['counts'], {'eligible': 2})


@unittest.skipUnless(browsers.BROWSER, 'Chromium required')
class CellReviewUITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.scratch = Path(self.temp.name)
        self.root = self.scratch / 'project'
        self.root.mkdir()
        built, _ = fixture(self.root, scenes=['A', 'B'])
        self.index, self.bundle = built['index'], Path(built['out'])
        for scene in self.index['scenes'].values():
            channels = scene['channels']
            channels['DNA'], channels['Shared'] = channels['Red'], channels['Green']
        self.store = self.root / 'store'
        self.index['project'] = dict(root=str(self.root), annotation_store=str(self.store),
                                     project_id='ui-test', config_file='project_config.txt',
                                     store_relative='store', mailbox_relative='mail')
        write_runtime(self.bundle, self.index)
        self.settings = dict(columns=['Source 0', 'Source 1'], output_column='Reviewed',
                             consensus_column='Consensus', reviewer='human', seed=31,
                             presets=[{'labels': ['B'], 'markers': ['Red', 'Shared']},
                                      {'labels': ['T'], 'markers': ['Green', 'Shared']}],
                             styles={'DNA': {'gain': 1.2}}, nuclear_channel='DNA',
                             schema_confirmed=True, padding=1, pixels=96)
        self.records = [make_record(self.index['context'], column='source'+str(i), name='Source '+str(i),
                                   scope=['A'], changes=values, record_id='r_source_'+str(i))
                        for i, values in enumerate([{'A_1': 'B', 'A_2': 'B', 'A_3': 'T'},
                                                    {'A_1': 'T', 'A_2': 'B', 'A_3': 'B'}])]

    def page(self, script, *, smoke=False, settings=None, bootstrap=''):
        launch = dict(records=self.records, review_settings=settings or self.settings, review_preview=smoke)
        bootstrap = '<script>window.DASV_LAUNCH=' + json.dumps(launch) + ';' + r"""
window.PUBLICATIONS=0;window.FOLDER_CALLS=0;
DASV.folder.create=()=>{FOLDER_CALLS++;if(DASV_LAUNCH.review_preview)throw new Error('Smoke constructed a folder publisher');return {
 publish:async records=>{PUBLICATIONS++;if(window.SAVE_HOOK)await SAVE_HOOK();if(window.FAIL_SAVE)throw new Error('Injected save failure');return {status:'written',ids:records.map(r=>r.id)};},
 read:async()=>({records:[],errors:[],pending:[]}),choose:async()=>{},name:()=>'memory'};};
window.showDirectoryPicker=()=>{throw new Error('Unexpected folder picker');};
</script>""" + '<script>' + bootstrap + '</script>'
        shell = (self.bundle / 'cell_review.html').read_text(encoding='utf-8')
        shell = shell.replace('<script src="cell_review.js">', bootstrap + '<script src="cell_review.js">')
        harness = '<script>' + HELPERS + r"""
(async()=>{const out=document.createElement('pre');out.id='UI_TEST';document.body.append(out);
try{await wait(()=>document.getElementById('DASV_APP_READY').textContent);
const app=DASV_REVIEW_APP,$=id=>document.getElementById(id);
const state=()=>JSON.parse($('DASV_CELL_REVIEW_STATE').textContent);
""" + script + r"""
out.textContent=JSON.stringify({ok:true});}catch(e){out.textContent=JSON.stringify({ok:false,error:e.message,stack:e.stack});}})();</script>"""
        path = self.bundle / 'ui_test.html'
        path.write_text(shell.replace('</body>', harness + '</body>'), encoding='utf-8')
        result = run_html(path, 'UI_TEST', browser=browsers.BROWSER, timeout=90)
        self.assertTrue(result.get('ok'), result)

    def five_cases(self):
        self.records = [make_record(self.index['context'], column='source'+str(i), name='Source '+str(i),
                                    scope=['A', 'B'], changes={obs: label for ids in self.index['context']['scenes'].values()
                                                             for obs in ids}, record_id='r_source_'+str(i))
                        for i, label in enumerate(['B', 'T'])]

    def test_plain_marker_helper_has_no_engine_or_label_policy(self):
        self.page(r"""
const container=document.createElement('div'),changes=[],slots=[
 {channel:'literal <marker>',color:'#999999',gain:2.5,visible:false},
 {channel:'Other',color:'#ff6347',gain:1,visible:true}];
DASV.markerControls.render(container,slots,(channel,visible)=>changes.push({channel,visible}));
document.body.append(container);
const inputs=container.querySelectorAll('input');
check(inputs.length===2&&!inputs[0].checked&&inputs[1].checked,'Helper interpreted slots or colors');
check(container.textContent==='literal <marker> x2.5Other x1'&&!container.querySelector('marker'),'Helper changed literal label/gain');
inputs[0].click();check(changes.length===1&&changes[0].channel===slots[0].channel&&changes[0].visible,'Callback contract');
const enter=new KeyboardEvent('keydown',{key:'Enter',bubbles:true,cancelable:true});inputs[0].dispatchEvent(enter);
check(enter.defaultPrevented&&changes.length===1,'Enter activated marker');
check(!slots[0].visible,'Helper mutated source slots');
DASV.markerControls.render(container,[],()=>{});check(!container.childNodes.length,'Render appended stale controls');
container.remove();
check((await DASV_SESSION.transcript()).entries.length===0&&PUBLICATIONS===0,'Helper called engine');
""")

    def test_markers_reuse_planes_preserve_colors_selection_and_prepared_frames(self):
        self.five_cases()
        self.page(r"""
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
app.choose(2);await wait(()=>DASV_SESSION.snapshot().review.issued[app.observation().presentation_id].selected===app.observation().candidates[1]);
$('inspect').click();
const initial=structuredClone(app.observation()),buffer=state().prepared.slice(),zoom=$('stage').style.getPropertyValue('--review-zoom');
const future=buffer.map(id=>DASV_SESSION.reviewCanvas(id,'no_call'));
const channel=initial.discriminating_markers[1][0],input=()=>Array.from($('channels').querySelectorAll('input')).find(i=>i.dataset.marker===channel);
check(input()&&input().checked&&!$('channels').querySelector('[data-marker="DNA"]'),'Marker/nuclear controls mixed');
check($('channels').textContent.includes(channel+' x1'),'Legend lost gain');
const before=(await DASV_SESSION.transcript()).entries.length,stats=RENDERERS.at(-1).stats(),read=DASV.files.read,materialize=DASV.records.materialize;
DASV.files.read=()=>{throw new Error('Marker change reread source');};
DASV.records.materialize=()=>{throw new Error('Marker change rematerialized annotations');};
input().checked=false;await input().onchange();
check(app.observation().hidden_markers.join(',')===channel&&!input().checked,'Marker checkbox did not persist unchecked');
check(app.observation().previews.every(slots=>slots.every(s=>s.channel!==channel)),'Hidden marker still rendered');
check(state().prepared.join(',')===buffer.join(',')&&buffer.every((id,i)=>DASV_SESSION.reviewCanvas(id,'no_call')===future[i]),'Marker change dropped/reordered/rerendered future frames');
check(app.observation().presentation_id===initial.presentation_id&&app.observation().case_id===initial.case_id&&state().selected===2&&app.observation().selected===initial.candidates[1],'Marker change changed case/choice');
check(JSON.stringify(app.observation().region)===JSON.stringify(initial.region)&&$('stage').style.getPropertyValue('--review-zoom')===zoom,'Marker change changed crop/zoom');
for(const side of [0,1,2]){app.choose(side,false);check(!input().checked,'Switching side reset marker visibility');}
input().checked=true;await input().onchange();
check(!app.observation().hidden_markers.length&&JSON.stringify(app.observation().marker_controls)===JSON.stringify(initial.marker_controls),'Re-enable changed slot colors/gains/order');
check(RENDERERS.at(-1).stats().plane_builds===stats.plane_builds,'Marker toggle rebuilt source planes');
const entries=(await DASV_SESSION.transcript()).entries.slice(before);
check(entries.length===2&&entries.every(e=>e.ok&&e.name==='review.preview'&&Object.keys(e.args).sort().join(',')==='hidden_markers,presentation_id'),'Marker event did not record exactly one presentation-only command');
check(PUBLICATIONS===1,'Marker change published edits');
DASV.files.read=read;DASV.records.materialize=materialize;
input().checked=false;await input().onchange();await app.submit('no_call');await wait(()=>!state().prefetching);
check(app.observation().presentation_id===buffer[0]&&!app.observation().hidden_markers.length,'New presentation inherited hidden markers or reordered queue');
check(Array.from($('channels').querySelectorAll('input')).every(i=>i.checked),'New case checkbox visibility did not reset');
""", bootstrap=r"""
window.RENDERERS=[];const createRenderer=DASV.render.create;
DASV.render.create=(...args)=>{const renderer=createRenderer(...args);RENDERERS.push(renderer);return renderer;};
""")

    def test_optional_marker_checkbox_is_green_and_resets_without_losing_lookahead(self):
        for scene in self.index['scenes'].values():scene['channels']['Aux']=scene['channels']['Red']
        write_runtime(self.bundle,self.index)
        self.five_cases()
        self.page(r"""
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
app.choose(2);await wait(()=>DASV_SESSION.snapshot().review.issued[app.observation().presentation_id].selected===app.observation().candidates[1]);
const initial=structuredClone(app.observation()),buffer=state().prepared.slice(),future=buffer.map(id=>DASV_SESSION.reviewCanvas(id,'no_call'));
const input=()=>Array.from($('channels').querySelectorAll('input')).find(i=>i.dataset.marker==='Aux');
check(input()&&!input().checked&&input().parentElement.style.color==='rgb(34, 197, 94)','Extra not green / off by default');
const pending=JSON.stringify(DASV_SESSION.pending()),before=(await DASV_SESSION.transcript()).entries.length;
input().checked=true;await input().onchange();
const current=app.observation();
check(current.extra_markers.join(',')==='Aux'&&input().checked,'Extra checkbox did not enable channel');
check(current.previews.every(p=>p.filter(s=>s.channel==='Aux'&&s.color==='#22c55e').length===1),'Extra not present in all three images');
check(current.presentation_id===initial.presentation_id&&current.selected===initial.candidates[1]&&state().selected===2,'Extra changed case or selection');
check(state().prepared.join(',')===buffer.join(',')&&buffer.every((id,i)=>DASV_SESSION.reviewCanvas(id,'no_call')===future[i]),'Extra invalidated future cases');
check(JSON.stringify(DASV_SESSION.pending())===pending,'Extra wrote annotations');
input().checked=false;await input().onchange();
check(!app.observation().extra_markers.length&&!input().checked,'Extra off failed');
const events=(await DASV_SESSION.transcript()).entries.slice(before).filter(e=>'extra_markers' in e.args);
check(events.length===2&&events.every(e=>e.ok&&e.name==='review.preview'&&!('choice' in e.args)),'Extra checkbox did not use recorded preview path');
input().checked=true;await input().onchange();await app.submit('no_call');await wait(()=>!state().prefetching);
check(app.observation().presentation_id===buffer[0]&&!app.observation().extra_markers.length&&!input().checked,'Extra leaked into the next cell');
""")

    def test_marker_waits_for_lookahead_and_disables_rapid_changes(self):
        self.five_cases()
        self.page(GATED_LOOKAHEAD + r"""
$('start').click();await wait(()=>releaseTopup);
const id=app.observation().presentation_id,inputs=Array.from($('channels').querySelectorAll('input'));
inputs[0].checked=false;const changing=inputs[0].onchange();
check(state().busy&&Array.from($('channels').querySelectorAll('input')).every(i=>i.disabled),'Marker change did not disable controls');
check(!reviewEvents.some(e=>'hidden_markers' in e.args),'Marker command overtook lookahead');
inputs[1].checked=false;await inputs[1].onchange();await app.submit('no_call');await $('show-shared').onchange();await $('save').onclick();
releaseTopup();await changing;
check(app.observation().presentation_id===id&&state().prepared.join(',')===batches[0].slice(1).join(','),'Marker change invalidated prepared buffer');
check(reviewEvents.filter(e=>'hidden_markers' in e.args).length===1&&!reviewEvents.some(e=>e.name==='review.submit'),'Rapid actions raced busy marker change');
check(!state().busy&&PUBLICATIONS===1&&maxTopups===1,'Marker completion saved or overlapped work');
await app.submit('no_call');await wait(()=>!state().prefetching);
check(app.observation().presentation_id===batches[0][1]&&!app.observation().hidden_markers.length,'Marker action lost/reset future presentation');
""")

    def test_marker_failure_restores_checkbox_and_stale_callbacks_are_refused(self):
        self.page(r"""
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
const original=DASV_SESSION.do;let attempts=0;
DASV_SESSION.do=async(name,args,options)=>{
 if('hidden_markers' in args){attempts++;return {ok:false,error:'Injected marker refusal'};}
 return original(name,args,options);
};
const input=$('channels').querySelector('input'),channel=input.dataset.marker;
input.checked=false;await input.onchange();
check(attempts===1&&!app.observation().hidden_markers.length,'Failed change committed hidden markers');
check(Array.from($('channels').querySelectorAll('input')).find(i=>i.dataset.marker===channel).checked&&!state().busy,'Failed change did not restore checked/enabled state');
check($('notice').textContent.includes('Injected marker refusal'),'Failure was not visible');
const unknown=$('channels').querySelector('input');app.observation().marker_controls=[];unknown.checked=false;await unknown.onchange();
check(attempts===1&&$('notice').textContent.includes('Unknown or stale'),'Unknown control reached engine');
await app.next();await wait(()=>!state().prefetching);input.checked=false;await input.onchange();
check(attempts===1&&!app.observation().hidden_markers.length&&$('notice').textContent.includes('Unknown or stale'),'Stale callback changed a different presentation');
""")

    def test_marker_keyboard_does_not_submit_and_arrows_still_compare(self):
        self.page(r"""
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
let input=$('channels').querySelector('input');input.focus();
input.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true,cancelable:true}));
check(state().selected===1&&!state().busy,'Enter on checkbox submitted a judgment');
input.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true,cancelable:true}));
check(state().selected===2,'Checkbox focus stole arrow navigation');
input=$('channels').querySelector('input');input.focus();
input.dispatchEvent(new MouseEvent('click',{bubbles:true,detail:1}));
await wait(()=>!state().busy&&!state().prefetching);
check(document.activeElement?.dataset?.marker===undefined,'Pointer marker click stole keyboard focus');
check(PUBLICATIONS===1&&(await DASV_SESSION.transcript()).entries.every(e=>e.name!=='review.submit'),'Checkbox click/Enter made a call');
document.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowLeft',bubbles:true,cancelable:true}));
check(state().selected===1,'Navigation lost after checkbox click');
""")

    def test_shared_and_context_slots_follow_public_controls_not_label_or_color_policy(self):
        self.page(r"""
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
const marker=channel=>Array.from($('channels').querySelectorAll('input')).find(i=>i.dataset.marker===channel);
check(!marker('Shared'),'Standard shared marker shown while disabled');
$('show-shared').checked=true;await $('show-shared').onchange();await wait(()=>!state().prefetching);
check(marker('Shared')?.checked,'Enabled shared marker has no checkbox');
marker('Shared').checked=false;await marker('Shared').onchange();
check(marker('Shared')&&!marker('Shared').checked,'Hidden shared checkbox disappeared');
$('layer-nuclear').checked=false;await $('layer-nuclear').onchange();await wait(()=>!state().prefetching);
check(!marker('Shared').checked&&app.observation().hidden_markers.includes('Shared'),'Base layer change reset marker visibility');
const stale=marker('Shared');$('show-shared').checked=false;await $('show-shared').onchange();await wait(()=>!state().prefetching);
const before=(await DASV_SESSION.transcript()).entries.length;stale.checked=true;await stale.onchange();
check(!marker('Shared')&&(await DASV_SESSION.transcript()).entries.length===before,'Stale shared checkbox sent unknown control');
""")
        self.page(r"""
const current=app.observation(),inputs=Array.from($('channels').querySelectorAll('input'));
check(JSON.parse($('DASV_APP_READY').textContent).ok,'Context smoke blocked');
check(!current.show_shared&&inputs.some(i=>i.dataset.marker==='Shared'),'Named-context common marker hidden by shared policy');
check(inputs.length===current.marker_controls.length,'UI reinterpreted public marker controls');
check(!current.shared_markers.length&&current.marker_controls.every(s=>s.color!=='#999999'),'Named preset did not own its common marker');
""", smoke=True, settings={**self.settings, 'presets': [
            {'labels': ['B'], 'markers': ['Red', 'Green', 'Shared'], 'context': True},
            {'labels': ['T'], 'markers': ['Green', 'Shared']}]})

    def test_marker_legend_keeps_desktop_choices_visible_and_mobile_width_contained(self):
        left = ['Context marker '+str(i) for i in range(7)]
        right = ['Named marker '+str(i) for i in range(7)]
        for scene in self.index['scenes'].values():
            for marker in left + right:
                scene['channels'][marker] = scene['channels']['Red']
        write_runtime(self.bundle, self.index)
        self.page(r"""
check(app.observation().marker_controls.filter(s=>s.role==='candidate').length===14&&$('channels').querySelectorAll('input').length===17,'Full panel plus optional controls layout was not exercised');
const content=document.querySelector('header').outerHTML+$('workspace').outerHTML;
for(const [width,height]of [[1366,768],[1920,1080],[390,844]]){
 const frame=document.createElement('iframe');frame.style.width=width+'px';frame.style.height=height+'px';frame.style.border='0';
 const loaded=new Promise(resolve=>frame.onload=resolve);
 frame.srcdoc='<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><style>'+document.querySelector('style').textContent+'</style><body>'+content+'</body>';
 document.body.append(frame);await loaded;
 const doc=frame.contentDocument,choices=doc.getElementById('choices').getBoundingClientRect();
 check(doc.documentElement.scrollWidth<=width,'Marker labels overflow '+width+'px viewport');
 if(width>650)check(choices.bottom<=height,'Marker labels pushed choices below desktop viewport');
 frame.remove();
}
""", smoke=True, settings={**self.settings, 'presets': [
            {'labels': ['B'], 'markers': left}, {'labels': ['T'], 'markers': right}]})

    def test_first_frame_is_fast_and_submit_waits_for_single_background_topup(self):
        self.five_cases()
        self.page(GATED_LOOKAHEAD + r"""
$('start').click();await wait(()=>releaseTopup);
const first=app.observation().presentation_id;
check(reviewEvents.filter(e=>e.name==='review.next').map(e=>e.args.count).join(',')==='1,3','Initial queue command order');
check(Object.keys(DASV_SESSION.snapshot().review.issued).length===1,'Initial next issued too many cases');
check(!state().busy&&!document.querySelector('#choices button').disabled&&!$('show-shared').disabled,'Background I/O kept controls busy');
check($('stage').querySelector('canvas')&&state().prepared.length===0,'Current frame was not shown first');
const submission=app.submit('no_call');await app.submit('no_call');
check(state().busy&&!reviewEvents.some(e=>e.name==='review.submit'),'Submit raced lookahead');
releaseTopup();await submission;
check(app.observation().presentation_id===batches[0][1],'Submit skipped or reordered the next issued case');
check(!state().busy&&PUBLICATIONS===2,'Submit waited for its refill or saved twice');
await wait(()=>!state().prefetching);
check(state().prepared.length===2&&!state().prepared.includes(app.observation().presentation_id),'Refill did not leave two distinct future cases');
check(maxTopups===1&&reviewEvents.filter(e=>e.name==='review.submit').length===1,'Duplicate concurrent work');
const names=reviewEvents.map(e=>e.name),at=names.indexOf('review.submit');
check(names[at+1]==='store.save'&&names[at+2]==='review.next','Decision/save/refill order');
const second=app.observation().presentation_id;
let releaseSave;window.SAVE_HOOK=()=>new Promise(resolve=>{releaseSave=resolve;});holdTopup=true;
const later=app.submit('no_call');await wait(()=>releaseSave);
check(app.observation().presentation_id===second&&state().busy,'Advanced before confirmed save');
window.SAVE_HOOK=null;releaseSave();await later;await wait(()=>releaseTopup);
check(!state().busy&&app.observation().presentation_id===batches[1][1],'Refill blocked next-case controls');
releaseTopup();await wait(()=>!state().prefetching);
check(state().prepared.length===2&&maxTopups===1,'Repeated refill did not retain current plus two');
""")

    def test_shared_toggle_waits_for_old_topup_and_rebuilds_future_frames(self):
        self.five_cases()
        self.page(GATED_LOOKAHEAD + r"""
$('start').click();await wait(()=>releaseTopup);
const initial=structuredClone(app.observation());app.choose(2);$('inspect').click();
const zoom=$('stage').style.getPropertyValue('--review-zoom');
$('show-shared').checked=true;const toggled=$('show-shared').onchange();
check(!reviewEvents.some(e=>'show_shared' in e.args),'Toggle overtook in-flight lookahead');
releaseTopup();await toggled;
check(app.observation().presentation_id===initial.presentation_id&&state().selected===2,'Toggle changed case/selection');
check(app.observation().show_shared&&state().prepared.length===0,'Toggle retained stale prepared cases');
check(JSON.stringify(app.observation().region)===JSON.stringify(initial.region)&&$('stage').style.getPropertyValue('--review-zoom')===zoom,'Toggle changed evidence framing');
await wait(()=>!state().prefetching);
check(state().prepared.join(',')===batches[0].slice(1).join(','),'Appearance rebuild reissued/reordered presentations');
await app.submit('no_call');await wait(()=>!state().prefetching);
check(app.observation().presentation_id===batches[0][1]&&app.observation().show_shared,'Stale lookahead replaced toggled evidence');
check(app.observation().previews.every(slots=>slots.some(s=>s.channel==='Shared'&&s.color==='#999999')),'Next canvas lacks shared slots');
check(maxTopups===1,'Appearance refresh overlapped topups');
""")

    def test_previous_waits_for_topup_and_restores_deferred_case_order(self):
        self.five_cases()
        self.page(GATED_LOOKAHEAD + r"""
$('start').click();await wait(()=>releaseTopup);const first=app.observation().case_id;
releaseTopup();await wait(()=>!state().prefetching);holdTopup=true;
await app.submit('no_call');await wait(()=>releaseTopup);
const second=app.observation().case_id;const previous=$('previous').onclick();
check(!reviewEvents.some(e=>e.name==='review.previous'),'Previous raced lookahead');
releaseTopup();await previous;
check(app.observation().case_id===first&&state().selected===1,'Previous did not reopen prior answer neutrally');
await wait(()=>!state().prefetching);
check(!state().prepared.includes(app.observation().presentation_id),'Previous duplicated current in buffer');
await app.submit('no_call');await wait(()=>!state().prefetching);
check(app.observation().case_id===second,'Previous lost the suspended current case');
const ids=Object.keys(DASV_SESSION.snapshot().review.issued);
check(new Set(ids).size===ids.length&&maxTopups===1,'Previous overlapped/reissued queue work');
""")

    def test_explicit_next_waits_for_background_and_keeps_issued_order(self):
        self.five_cases()
        self.page(GATED_LOOKAHEAD + r"""
$('start').click();await wait(()=>releaseTopup);const first=app.observation().presentation_id;
const advancing=app.next();check(app.observation().presentation_id===first,'Advance raced background');
releaseTopup();await advancing;await wait(()=>!state().prefetching);
check(app.observation().presentation_id===batches[0][1],'Advance did not use prepared second frame');
check(PUBLICATIONS===1&&!reviewEvents.some(e=>e.name==='review.submit'),'Navigation made a judgment');
check(!state().prepared.includes(app.observation().presentation_id)&&maxTopups===1,'Advance duplicated current/overlapped work');
""")

    def test_retry_save_never_abandons_unjudged_case_and_failed_save_retains_decision(self):
        self.page(r"""
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
const first=app.observation().presentation_id;
await $('save').onclick();await wait(()=>!state().prefetching);
check(app.observation().presentation_id===first&&!state().pending_advance,'Ordinary Save abandoned an unanswered case');
window.FAIL_SAVE=true;await app.submit('no_call');
check(app.observation().presentation_id===first&&state().pending_advance&&state().save_pending===1,'Failed save lost the staged decision');
check(Array.from($('channels').querySelectorAll('input')).every(i=>i.disabled),'Failed save left marker controls enabled');
check(!state().busy&&!state().prefetching&&$('show-shared').disabled&&document.querySelector('#choices button').disabled,'Unsaved decision allowed more work');
const publications=PUBLICATIONS;await app.submit('no_call');check(PUBLICATIONS===publications,'Duplicate decision retried instead of save');
await app.next();
check(app.observation().presentation_id===first&&state().pending_advance&&state().save_pending===1,'Exported next bypassed failed-save guard');
window.FAIL_SAVE=false;await $('save').onclick();await wait(()=>!state().prefetching);
check(app.observation().presentation_id!==first&&!state().pending_advance&&state().save_pending===0,'Retry Save did not confirm then advance');
check((await DASV_SESSION.transcript()).entries.filter(e=>e.name==='review.submit').length===1,'Save retry submitted twice');
""")

    def test_missing_shared_marker_is_visible_and_toggle_recovery_preserves_selection(self):
        settings = {**self.settings, 'presets': [{'labels': ['B'], 'markers': ['Red', 'CD8']},
                                               {'labels': ['T'], 'markers': ['Green', 'CD8']}]}
        self.page(r"""
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
const initial=structuredClone(app.observation());app.choose(2);$('inspect').click();
const zoom=$('stage').style.getPropertyValue('--review-zoom');
check(initial.ready&&initial.absent_markers.includes('CD8'),'Hidden absent shared marker blocked initial case');
$('show-shared').checked=true;await $('show-shared').onchange();await wait(()=>!state().prefetching);
check(!app.observation().ready&&!$('stage').querySelector('canvas'),'Missing visible CD8 used substitute evidence');
check($('notice').textContent.includes('Blocked:')&&$('notice').textContent.includes('CD8'),'Toggle retained stale Ready notice');
check(state().selected===2&&app.observation().presentation_id===initial.presentation_id,'Blocked toggle changed selection/presentation');
$('show-shared').checked=false;await $('show-shared').onchange();await wait(()=>!state().prefetching);
check(app.observation().ready&&$('notice').textContent.startsWith('Ready.')&&$('stage').querySelector('canvas'),'Recovery did not restore Ready/canvas');
check(state().selected===2&&app.observation().selected===initial.candidates[1],'Recovery reset selected side');
check(JSON.stringify(app.observation().region)===JSON.stringify(initial.region)&&$('stage').style.getPropertyValue('--review-zoom')===zoom,'Recovery changed crop/zoom');
check(PUBLICATIONS===1,'Toggle/recovery published a judgment');
""", settings=settings)

    def test_one_empty_distinguishing_side_is_renderable_in_smoke(self):
        settings = {**self.settings, 'presets': [{'labels': ['B'], 'markers': ['Red', 'Shared']},
                                               {'labels': ['T'], 'markers': ['Shared']}]}
        self.page(r"""
const ready=JSON.parse($('DASV_APP_READY').textContent);
check(ready.ok&&ready.ready_count===2&&ready.blocked_pairs.length===0,'Single empty side blocked review');
check(ready.cases.every(c=>c.discriminating_markers.some(markers=>markers.length===0)&&c.discriminating_markers.some(markers=>markers.length===1)),'Empty side not represented literally');
check($('stage').querySelector('canvas')&&PUBLICATIONS===0,'Empty side failed rendering or published');
""", smoke=True, settings=settings)

    def test_failed_smoke_topup_does_not_pass_as_complete_preview(self):
        self.page(r"""
const ready=JSON.parse($('DASV_APP_READY').textContent);
check(!ready.ok&&ready.error.includes('Injected background I/O'),'Smoke passed partial background failure');
check(ready.judgments_published===0&&PUBLICATIONS===0,'Failed topup published');
""", smoke=True, bootstrap=r"""
const create=DASV.createSession;DASV.createSession=(...args)=>{const engine=create(...args),original=engine.do;
engine.do=async(name,args,options)=>name==='review.next'&&args.count===3?{ok:false,error:'Injected background I/O'}:original(name,args,options);return engine;};
""")

    def test_full_buffer_is_not_refilled_by_unrelated_saves_or_exports(self):
        self.five_cases()
        self.page(r"""
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
const before=(await DASV_SESSION.transcript()).entries.filter(e=>e.name==='review.next').length;
await $('save').onclick();DASV.app.download=()=>{};await $('export').onclick();await $('transcript').onclick();
check(!state().prefetching&&state().prepared.length===2,'Unrelated operation disturbed a full buffer');
check((await DASV_SESSION.transcript()).entries.filter(e=>e.name==='review.next').length===before,'Unrelated operation recorded redundant topup');
""")

    def test_background_failure_is_nonfatal_and_next_can_retry(self):
        self.page(r"""
const originalDo=DASV_SESSION.do;let fail=true;
DASV_SESSION.do=async(name,args,options)=>name==='review.next'&&args.count===3&&fail?{ok:false,error:'Injected background I/O'}:originalDo(name,args,options);
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
const first=app.observation().presentation_id;
check($('notice').textContent.includes('Background preparation failed')&&!document.querySelector('#choices button').disabled,'Background error blocked controls');
check(app.observation().presentation_id===first&&$('stage').querySelector('canvas'),'Background error lost current evidence');
fail=false;await app.submit('no_call');await wait(()=>!state().prefetching);
check(app.observation().presentation_id!==first&&PUBLICATIONS===2,'Could not recover from background I/O failure');
""")

    def test_pending_status_uses_count_api_without_copying_records(self):
        self.page(r"""
check(state().save_pending===0,'Initial pending count');
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
app.choose(0);await app.submit('no_call');await wait(()=>!state().prefetching);
check(state().save_pending===0,'Pending count after save');
""", bootstrap=r"""
const create=DASV.createSession;DASV.createSession=(...args)=>{const engine=create(...args);
if(typeof engine.pendingCount!=='function')throw new Error('Core count API missing');
engine.pending=()=>{throw new Error('UI copied pending records for status');};return engine;};
""")

    def test_folder_path_copy_and_stable_picker_id_never_use_path_startin(self):
        self.page(r"""
check($('project-root').textContent===DASV_BUNDLE.project.root,'Expected exact project root not shown');
await $('copy-project-root').onclick();check(COPIED===DASV_BUNDLE.project.root,'Copy path differs from displayed root');
await $('grant').onclick();await $('grant').onclick();
check(PICKERS.length===2&&PICKERS[0].id===PICKERS[1].id&&/^[A-Za-z0-9_-]{1,32}$/.test(PICKERS[0].id),'Picker ID not stable/supported');
check(PICKERS[0].mode==='readwrite'&&!('startIn' in PICKERS[0])&&PICKERS[1].startIn===DIRECTORY,'Picker used arbitrary path as startIn');
check(BOUND.every(handle=>handle===DIRECTORY),'Project binding did not verify selected handle');
""", bootstrap=r"""
window.COPIED=null;Object.defineProperty(navigator,'clipboard',{value:{writeText:async text=>{COPIED=text;}},configurable:true});
window.PICKERS=[];window.BOUND=[];
window.DIRECTORY={queryPermission:async()=>'prompt',requestPermission:async()=>'granted'};
window.showDirectoryPicker=async options=>{PICKERS.push(options);return DIRECTORY;};
DASV.projectIO.bind=async handle=>{BOUND.push(handle);return {};};
""")

    def test_launch_reuses_already_granted_project_handle_without_picker(self):
        self.page(r"""
check(BOUND.length===1&&BOUND[0]===DASV_LAUNCH.projectHandle,'Launch did not reuse granted handle');
await $('grant').onclick();check(BOUND.length===2,'Open did not reuse already-granted handle');
check(!app.observation()&&PUBLICATIONS===0,'Folder access started/published review');
""", bootstrap=r"""
window.BOUND=[];DASV_LAUNCH.projectHandle={queryPermission:async()=>'granted',requestPermission:async()=>{throw new Error('Unnecessary permission prompt');}};
DASV.projectIO.bind=async handle=>{BOUND.push(handle);return {};};
""")

    def test_ui_fallback_pixels_are_256(self):
        self.page(r"""
$('start').click();await wait(()=>app.observation()&&!state().busy&&!state().prefetching);
check(app.observation().size.every(value=>value===256),'Human UI retained old pixel fallback');
""", settings={k: v for k, v in self.settings.items() if k != 'pixels'})

    def test_toggles_preserve_selection_and_refresh_invalidated_lookahead(self):
        self.page(r"""
check($('nuclear-channel').value==='DNA','Nuclear setting not populated');
$('start').click();await wait(()=>app.observation()&&!state().busy);
check(PUBLICATIONS===1,'Normal human Start did not save');
await wait(()=>!state().prefetching);
const initial=structuredClone(app.observation()),issued=Object.keys(DASV_SESSION.snapshot().review.issued);
check(issued.length===2,'No lookahead was prepared');
check(Object.values(initial.base_layers).every(Boolean),'Layers not default-on');
check(!state().show_shared&&!initial.show_shared&&!$('show-shared').checked,'Shared markers not default-off');
check(initial.previews[0].every(s=>s.channel!=='Shared'),'Shared marker reached the legend');
document.querySelector('[data-side="2"]').dispatchEvent(new PointerEvent('pointermove',{clientX:40,clientY:10}));
await wait(()=>DASV_SESSION.snapshot().review.issued[initial.presentation_id].selected===initial.candidates[1]);
$('inspect').click();const zoom=$('stage').style.getPropertyValue('--review-zoom');
for(const key of ['nuclear','target','neighbors']){
 const before=$('stage').querySelector('canvas');$('layer-'+key).checked=false;await $('layer-'+key).onchange();
 check(app.observation().presentation_id===initial.presentation_id&&app.observation().case_id===initial.case_id,'Toggle changed case');
 check(state().selected===2&&app.observation().selected===initial.candidates[1],'Toggle changed selection');
 check(JSON.stringify(app.observation().region)===JSON.stringify(initial.region),'Toggle changed crop');
 check($('stage').style.getPropertyValue('--review-zoom')===zoom,'Toggle changed zoom');
 check($('stage').querySelector('canvas')!==before,'Toggle did not redraw');
}
const beforeShared=$('stage').querySelector('canvas');$('show-shared').checked=true;await $('show-shared').onchange();
check(app.observation().presentation_id===initial.presentation_id&&app.observation().case_id===initial.case_id,'Shared toggle changed case');
check(state().selected===2&&app.observation().selected===initial.candidates[1],'Shared toggle changed selection');
check(JSON.stringify(app.observation().region)===JSON.stringify(initial.region),'Shared toggle changed crop');
check($('stage').style.getPropertyValue('--review-zoom')===zoom,'Shared toggle changed zoom');
check($('stage').querySelector('canvas')!==beforeShared,'Shared toggle did not redraw');
check(app.observation().previews.every(slots=>slots.some(s=>s.channel==='Shared'&&s.color==='#999999')),'Shared slots not automatically neutral gray');
check($('channels').textContent.includes('Shared'),'Shared legend absent');
check(PUBLICATIONS===1,'A toggle published edits');
let transcript=await DASV_SESSION.transcript();
const previews=transcript.entries.filter(e=>e.name==='review.preview');
check(previews.some(e=>e.args.choice===initial.candidates[1]),'Hover not recorded');
const toggles=previews.filter(e=>e.args.base_layers);
check(toggles.length===3&&toggles.every(e=>!('choice' in e.args)&&Object.keys(e.args.base_layers).length===3),'Toggle command contract');
const shared=previews.filter(e=>'show_shared' in e.args);
check(shared.length===1&&shared[0].args.show_shared&&!('choice' in shared[0].args)&&!('base_layers' in shared[0].args),'Shared toggle command contract');
await app.submit('no_call');
check(PUBLICATIONS===2,'Human decision did not save');
check(app.observation().presentation_id===issued[1],'Lookahead presentation ID changed');
check($('stage').querySelector('canvas'),'Invalidated lookahead frame not refreshed');
check(state().selected===1,'Next case not neutral');
check(app.observation().show_shared,'Shared setting lost on advance');
await wait(()=>!state().prefetching);
transcript=await DASV_SESSION.transcript();const calls=transcript.entries.filter(e=>e.name==='review.next');
check(calls[0].args.count===1&&calls.slice(1).every(e=>e.args.count===3)&&calls.every(e=>e.args.capture===false),'First frame/top-up contract');
check(Object.values(calls.at(-1).args.base_layers).every(v=>v===false),'Next did not retain active layers');
""")

    def test_smoke_has_ready_counts_canvas_metadata_and_no_publications(self):
        self.page(r"""
const ready=JSON.parse($('DASV_APP_READY').textContent);
check(ready.ok&&ready.read_only&&ready.review_preview,'Smoke failed');
check(ready.counts.eligible===2&&ready.ready_count===2&&ready.blocked_count===0,'Missing smoke counts');
check(ready.cases.length===2&&ready.capture.canvas_size[0]===96&&!ready.capture.engine_grid_capture,'Missing real canvas metadata');
check(!$('workspace').hidden&&$('stage').querySelector('canvas'),'Smoke captured setup instead of review');
check(FOLDER_CALLS===0&&PUBLICATIONS===0,'Smoke used a folder publisher');
for(const id of ['grant','start','skip','previous','save','mail-review','mail-consensus','export'])check($(id).disabled,id+' not disabled');
const id=app.observation().presentation_id;await app.submit('no_call');
document.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
try{await app.save();throw new Error('Save was allowed');}catch(e){check(e.message.includes('Read-only'),'Wrong save refusal');}
check(app.observation().presentation_id===id,'Smoke submitted a decision');
const t=await DASV_SESSION.transcript();
check(t.entries.every(e=>!['store.save','store.load','review.submit'].includes(e.name)),'Smoke issued a publication command');
check(DASV_SESSION.pending().length===2&&ready.judgments_published===0,'In-memory outputs missing');
""", smoke=True)

    def test_ordinary_launch_remains_on_setup_without_starting_or_publishing(self):
        self.page(r"""
check(!$('setup').hidden&&$('workspace').hidden,'Ordinary launch skipped setup');
check(!app.observation()&&PUBLICATIONS===0,'Ordinary setup started or saved a task');
check((await DASV_SESSION.transcript()).entries.length===0,'Setup issued a review command');
""")

    def test_configured_initial_shared_markers_are_visible_on_first_case(self):
        self.page(r"""
const ready=JSON.parse($('DASV_APP_READY').textContent);
check(ready.ok&&ready.show_shared&&$('show-shared').checked,'Configured shared display was not enabled');
check(app.observation().show_shared,'First case lost shared display');
for(const slots of app.observation().previews){
 const shared=slots.filter(s=>s.channel==='Shared');
 check(shared.length===1&&shared[0].color==='#999999','Shared context missing or assigned to a side');
}
check(PUBLICATIONS===0,'Configured smoke published judgments');
""", smoke=True, settings={**self.settings, 'show_shared': True})

    def test_failed_smoke_reports_error_without_publication_or_folder_access(self):
        self.page(r"""
const ready=JSON.parse($('DASV_APP_READY').textContent);
check(!ready.ok&&ready.review_preview&&ready.read_only&&ready.error,'Setup error not reported');
check(ready.judgments_published===0&&FOLDER_CALLS===0&&PUBLICATIONS===0,'Failed smoke published');
check((await DASV_SESSION.transcript()).entries.every(e=>e.name!=='store.save'),'Failed smoke requested a save');
""", smoke=True, settings={**self.settings, 'nuclear_channel': ''})

    def test_blocked_pairs_are_in_private_operator_report_and_smoke(self):
        settings = {**self.settings, 'presets': [{'labels': ['B', 'T'], 'markers': ['Shared']}]}
        self.page(r"""
const ready=JSON.parse($('DASV_APP_READY').textContent);
check(!ready.ok&&ready.blocked_count===2&&ready.blocked_pairs.length===1,'Blocked smoke passed');
const pair=ready.blocked_pairs[0];
check(pair.labels.join(',')==='B,T'&&pair.no_distinguishing.join(',')==='B,T'&&pair.count===2,'Blocked inventory incorrect');
check($('setup-report').hidden,'Operator report visible to reviewer');
$('operator-report').click();
check(!$('setup-report').hidden&&$('workspace').hidden,'Operator report not isolated');
check($('blocked-pairs').textContent.includes('B / T | B, T | 2'),'Blocked pair not listed');
$('operator-report').click();check($('setup-report').hidden&&!$('workspace').hidden,'Return to review failed');
check(PUBLICATIONS===0&&FOLDER_CALLS===0,'Blocked smoke published');
""", smoke=True, settings=settings)

    def test_capture_app_reads_store_without_modifying_project(self):
        for record in self.records:
            write_record(self.store, record, self.index['context'])
        paths_before = {str(p.relative_to(self.root)) for p in self.root.rglob('*')}
        before = {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        locations = dict(root=self.root, bundle=self.bundle, store=self.store, dataset=self.index['context']['dataset'])
        with patch.object(app_pilot, 'project_locations', return_value=locations):
            result = app_pilot.capture_app(self.root, 'cell_review',
                                          launch={'review_preview': True, 'review_settings': self.settings},
                                          out=self.scratch/'capture', browser=browsers.BROWSER)
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['ready_count'], 2)
        self.assertTrue((self.scratch/'capture/cell_review.png').is_file())
        after = {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(before, after, 'Read-only smoke changed project files')
        self.assertEqual(paths_before, {str(p.relative_to(self.root)) for p in self.root.rglob('*')},
                         'Read-only smoke created or removed project paths')
        self.assertFalse((self.root/'mail').exists())


if __name__ == '__main__':
    unittest.main()
