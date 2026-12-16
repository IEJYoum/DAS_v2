"""Transcript recording, headless replay (evaluation) and the browser player (watching)."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import test_viewer_engine_browser as browser_tests
from test_viewer_engine_render import fixture, panel
from viewer.browser import run_html
from viewer.pilot import execute, replay
from viewer.records import load_store

POLYGON = [[0, 0], [2.5, 0], [2.5, 2.5], [0, 2.5]]  # contains the centroid of cell A_1 only


def session_requests():
    view = {**panel(), 'highlight': {'selection': 'roi', 'color': '#ffff00', 'opacity': 0.6},
            'polygon': {'points': POLYGON, 'color': '#ffff00'}}
    first = {'contract': 'dasv.pilot', 'version': 1, 'commands': [
        {'name': 'cells.select', 'operation': 'roi', 'note': 'outline the top-left cell',
         'args': {'scope': ['A'], 'predicate': 'all', 'polygon': POLYGON}},
        {'name': 'cells.select', 'operation': 'peek', 'dryRun': True, 'args': {'scope': ['A'], 'predicate': 'all'}},
        {'name': 'cells.label', 'operation': 'label', 'note': 'call it an aggregate',
         'args': {'column': 'ROI', 'selection': 'roi', 'value': 'aggregate', 'value_type': 'text'}},
        {'name': 'view.set', 'operation': 'show', 'note': 'show the ROI', 'args': {'panels': [view], 'columns': 1}},
        {'name': 'view.capture', 'operation': 'shot', 'args': {'panel': 'all'}},
        {'name': 'store.save', 'operation': 'save', 'args': {}}]}
    second = {'contract': 'dasv.pilot', 'version': 1, 'commands': [
        {'name': 'cells.label', 'operation': 'label', 'note': 'a retry of the same label',
         'args': {'column': 'ROI', 'selection': 'roi', 'value': 'aggregate', 'value_type': 'text'}},
        {'name': 'cells.label', 'operation': 'more', 'args': {'column': 'ROI', 'obs': ['A_2'], 'value': 'rim'}},
        {'name': 'columns.count', 'operation': 'tally', 'args': {'column': 'ROI', 'scope': 'all'}},
        {'name': 'store.save', 'operation': 'save2', 'args': {}},
        {'name': 'cells.forget', 'operation': 'oops', 'note': 'this one fails', 'args': {'selection': 'nope'}}]}
    return first, second


@unittest.skipUnless(browser_tests.BROWSER, 'Chromium is required for replay tests')
class ReplayTests(unittest.TestCase):
    def record(self, root):
        bundle, _ = fixture(root)
        first, second = session_requests()
        kwargs = dict(bundle=bundle['out'], session_path=root / 'session.json', capture_dir=root / 'captures',
                      transcript_path=root / 'transcript.json', browser=browser_tests.BROWSER)
        one = execute(first, root / 'store', **kwargs)
        self.assertTrue(one['ok'], one)
        two = execute(second, root / 'store', **kwargs)
        self.assertFalse(two['ok'])  # the deliberate last failure
        return bundle, json.loads((root / 'transcript.json').read_text(encoding='utf-8'))

    def test_two_call_session_transcript_replays_clean_with_identical_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, transcript = self.record(root)
            header, entries = transcript['header'], transcript['entries']
            self.assertEqual([e['operation'] for e in entries],
                             ['roi', 'peek', 'label', 'show', 'shot', 'save', 'label', 'more', 'tally', 'save2', 'oops'])
            self.assertEqual(entries[0]['note'], 'outline the top-left cell')
            self.assertEqual(entries[0]['summary']['count'], 1)
            self.assertTrue(entries[1]['dryRun'])
            self.assertTrue(entries[6]['duplicate'])
            self.assertEqual(entries[6]['duplicate_of'], entries[2]['n'])
            self.assertFalse(entries[-1]['ok'])
            self.assertEqual(entries[3]['summary']['panels'][0]['highlighted'], 1)
            self.assertEqual(len(entries[4]['summary']['sha256']), 64)
            self.assertEqual(entries[5]['summary'], {'status': 'written', 'ids': 1})
            self.assertEqual(transcript['missing'], [])
            created = [i for e in entries for i in e.get('created', [])]
            self.assertTrue(all(i.startswith('r' + header['session'] + '_') for i in created))
            stored = {r['id'] for r in load_store(root / 'store', bundle['index']['context'])['records']}
            self.assertEqual(stored, set(created))
            result = replay(root / 'transcript.json', bundle=bundle['out'], browser=browser_tests.BROWSER)
            self.assertEqual(result['status'], 'CLEAN', result)
            self.assertEqual(len(result['entries']), len(entries))
            self.assertFalse(result['entries'][-1]['replayed_ok'])
            # Replay never writes: the recorded store is unchanged.
            self.assertEqual({r['id'] for r in load_store(root / 'store', bundle['index']['context'])['records']}, stored)

    def test_changed_bundle_and_missing_baseline_are_not_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, transcript = self.record(root)
            (root / 'other').mkdir()
            other, _ = fixture(root / 'other', scenes=['A', 'B'])
            changed = replay(root / 'transcript.json', bundle=other['out'], browser=browser_tests.BROWSER)
            self.assertEqual(changed['status'], 'INCOMPATIBLE_INPUT', changed)
            transcript['header']['baseline'] = ['r_never_seen']
            (root / 'broken.json').write_text(json.dumps(transcript), encoding='utf-8')
            broken = replay(root / 'broken.json', bundle=bundle['out'], browser=browser_tests.BROWSER)
            self.assertEqual(broken['status'], 'INCOMPLETE_BASELINE', broken)
            # A recorded outcome that the replay cannot reproduce is a mismatch, not a pass.
            transcript['header']['baseline'] = []
            transcript['entries'][0]['summary']['count'] = 99
            (root / 'edited.json').write_text(json.dumps(transcript), encoding='utf-8')
            edited = replay(root / 'edited.json', bundle=bundle['out'], browser=browser_tests.BROWSER)
            self.assertEqual(edited['status'], 'MISMATCH', edited)
            self.assertEqual(edited['entries'][0]['mismatches'][0]['field'], 'summary')

    def test_player_steps_forward_and_back_to_identical_views_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, transcript = self.record(root)
            out = Path(bundle['out'])
            before = sorted(p.relative_to(out).as_posix() for p in out.rglob('*'))
            html = (out / 'player.html').read_text(encoding='utf-8')
            harness = """<script>const TRANSCRIPT=JSON.parse(%s);
(async()=>{const out=document.createElement('pre');out.id='DASV_TEST';
 const state=()=>JSON.parse(document.getElementById('DASV_PLAYER_STATE').textContent);
 try{await DASV_PLAYER.load(TRANSCRIPT);const total=state().total;
  await DASV_PLAYER.go(4);const shown=state();await DASV_PLAYER.go(total);const end=state();
  await DASV_PLAYER.go(2);const early=state();await DASV_PLAYER.go(4);const again=state();
  DASV_PLAYER.setMode(true);const items=Array.from(document.querySelectorAll('#log li'));items[2].click();
  while(state().position!==3)await new Promise(r=>setTimeout(r,50));
  const log={mode:state().mode,items:items.length,current:items.findIndex(li=>li.hasAttribute('aria-current')),note:items[0].querySelector('.note')?.textContent||null};
  out.textContent=JSON.stringify({ok:true,total,shown,end,early,again,log});}
 catch(e){out.textContent=JSON.stringify({ok:false,error:String(e.message||e)});}
 document.body.append(out);})();</script>""" % json.dumps(json.dumps(transcript)).replace('</', '<\\/')
            # A <base> keeps the player's relative script and data paths pointing into the bundle.
            page = html.replace('<meta charset="utf-8">', '<meta charset="utf-8"><base href="' + out.as_uri() + '/">', 1)
            (root / 'player_test.html').write_text(page.replace('</body>', harness + '</body>'), encoding='utf-8')
            result = run_html(root / 'player_test.html', 'DASV_TEST', browser=browser_tests.BROWSER, timeout=90)
            self.assertTrue(result['ok'], result)
            self.assertEqual(result['total'], 11)
            self.assertEqual(result['shown']['status'], 'CLEAN')
            # Past a skipped capture, later record IDs must still match the recording.
            self.assertEqual(result['end']['status'], 'CLEAN')
            self.assertEqual(result['shown']['panels'][0]['polygon'], 4)
            self.assertEqual(result['shown']['panels'][0]['highlighted'], 1)
            self.assertEqual(result['early']['panels'], [])  # before the first view.set nothing is drawn
            self.assertEqual(result['again']['token'], result['shown']['token'])
            # Log view lists every call; clicking one jumps to the state after it.
            self.assertEqual(result['log'], {'mode': 'log', 'items': 11, 'current': 2, 'note': 'outline the top-left cell'})
            self.assertEqual(sorted(p.relative_to(out).as_posix() for p in out.rglob('*')), before)


if __name__ == '__main__':
    unittest.main()
