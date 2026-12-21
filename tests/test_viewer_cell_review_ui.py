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
        built, _ = fixture(self.root)
        self.index, self.bundle = built['index'], Path(built['out'])
        channels = self.index['scenes']['A']['channels']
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

    def page(self, script, *, smoke=False, settings=None):
        launch = dict(records=self.records, review_settings=settings or self.settings, review_preview=smoke)
        bootstrap = '<script>window.DASV_LAUNCH=' + json.dumps(launch) + ';' + r"""
window.PUBLICATIONS=0;window.FOLDER_CALLS=0;
DASV.folder.create=()=>{FOLDER_CALLS++;if(DASV_LAUNCH.review_preview)throw new Error('Smoke constructed a folder publisher');return {
 publish:async records=>{PUBLICATIONS++;return {status:'written',ids:records.map(r=>r.id)};},
 read:async()=>({records:[],errors:[],pending:[]}),name:()=>'memory'};};
window.showDirectoryPicker=()=>{throw new Error('Unexpected folder picker');};
</script>"""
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

    def test_toggles_preserve_selection_and_refresh_invalidated_lookahead(self):
        self.page(r"""
check($('nuclear-channel').value==='DNA','Nuclear setting not populated');
$('start').click();await wait(()=>app.observation()&&!state().busy);
check(PUBLICATIONS===1,'Normal human Start did not save');
const initial=structuredClone(app.observation()),issued=Object.keys(DASV_SESSION.snapshot().review.issued);
check(issued.length===2,'No lookahead was prepared');
check(Object.values(initial.base_layers).every(Boolean),'Layers not default-on');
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
check(PUBLICATIONS===1,'A toggle published edits');
let transcript=await DASV_SESSION.transcript();
const previews=transcript.entries.filter(e=>e.name==='review.preview');
check(previews.some(e=>e.args.choice===initial.candidates[1]),'Hover not recorded');
const toggles=previews.filter(e=>e.args.base_layers);
check(toggles.length===3&&toggles.every(e=>!('choice' in e.args)&&Object.keys(e.args.base_layers).length===3),'Toggle command contract');
await app.submit('no_call');
check(PUBLICATIONS===2,'Human decision did not save');
check(app.observation().presentation_id===issued[1],'Lookahead presentation ID changed');
check($('stage').querySelector('canvas'),'Invalidated lookahead frame not refreshed');
check(state().selected===1,'Next case not neutral');
transcript=await DASV_SESSION.transcript();const calls=transcript.entries.filter(e=>e.name==='review.next');
check(calls.length===2&&calls.every(e=>e.args.capture===false),'Lookahead was not refetched without capture');
check(Object.values(calls[1].args.base_layers).every(v=>v===false),'Next did not retain active layers');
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
