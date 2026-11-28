"""CPU checks against actual existing prompts, caches and completed scores."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
PATH = ROOT/'experiments/physical_content_r20i11/benchmark600/common.py'
spec = importlib.util.spec_from_file_location('it11_benchmark_inputs', PATH)
inputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inputs)


class ExistingBenchmarkChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.cases = inputs.protocol()
        cls.registry = inputs.read(ROOT/'experiments/physical_content_r20i11/submissions/latest_formal.json')
        cls.source = Path(cls.registry['source'])
        cls.cfg = inputs.read(cls.source/'experiments/physical_content_r20i11/configs/candidate.json')
        cls.plan = inputs.make_plan(cls.cfg, cls.source, Path(cls.registry['run_dir'])/'step0400.pt')

    def test_exact600_and_official_hard180(self):
        self.assertEqual(len(self.cases), 600)
        self.assertEqual(sum(str(c['is_hard']) == '1' for c in self.cases), 180)
        self.assertEqual(len({c['id'] for c in self.cases}), 600)
        self.assertTrue(all('upsampled_caption' not in c and 'video_url' not in c for c in self.cases))

    def test_submission_copy_keeps_shared_data_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder)/'common.py'
            copy.write_text(PATH.read_text())
            spec = importlib.util.spec_from_file_location('copied_benchmark_inputs', copy)
            copied = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(copied)
            self.assertEqual(copied.BASE, ROOT)
            self.assertEqual(copied.protocol()[1], self.cases)

    def test_whitespace_distinct_prompts_survive_source_alias(self):
        duplicate_alias = [c for c in self.cases if c['source_id'] == 'PV0368']
        self.assertEqual([c['id'] for c in duplicate_alias], ['PV0271', 'PV0599'])
        self.assertNotEqual(duplicate_alias[0]['caption'], duplicate_alias[1]['caption'])
        self.assertEqual(duplicate_alias[0]['caption'].strip(), duplicate_alias[1]['caption'].strip())
        self.assertEqual([str(c['is_hard']) for c in duplicate_alias], ['0', '1'])

    def test_one_to_four_partitions_have_no_duplicates_or_omissions(self):
        expected = {c['id'] for c in self.cases}
        for count in range(1, 5):
            parts = [inputs.partition(self.cases, i, count) for i in range(count)]
            flat = [c['id'] for p in parts for c in p]
            self.assertEqual(len(flat), 600)
            self.assertEqual(set(flat), expected)
            self.assertLessEqual(max(map(len, parts))-min(map(len, parts)), 1)
        with self.assertRaises(ValueError):
            inputs.partition(self.cases, 0, 5)

    def test_actual_cached_noise_and_text_are_reused(self):
        import torch
        for case in (self.cases[0], self.cases[299], self.cases[599]):
            actual = inputs.load_case(case, device='cpu')
            folder = inputs.CACHE/case['id']
            original = torch.load(folder/'noise.pt', map_location='cpu', weights_only=True)
            cached = torch.load(folder/'conditions.pt', map_location='cpu', weights_only=True)
            self.assertTrue(torch.equal(actual['noise'], original.float()))
            self.assertTrue(torch.equal(actual['text'], cached['text'].float()))
            self.assertTrue(torch.equal(actual['null_text'], cached['null_text'].float()))
            self.assertEqual(actual['seed'], 42+case['index'])
            self.assertNotIn('words', actual['evidence'])
            self.assertNotIn('request_words', actual['evidence'])
            self.assertNotIn('phys_law', actual['evidence'])
            self.assertFalse(any(actual['null_evidence']['relations']))

    def test_physical_time_matches_the16fps_export_without_cache_mutation(self):
        import torch
        actual = inputs.load_case(self.cases[0], device='cpu')
        expected = torch.arange(0, 81, 4, dtype=torch.float32)[None]/16
        self.assertTrue(torch.equal(actual['video_times'], expected))
        self.assertEqual(actual['video_times'][0, -1].item(), 5.)
        cached = torch.load(inputs.CACHE/self.cases[0]['id']/'conditions.pt',
                            map_location='cpu', weights_only=True)
        self.assertAlmostEqual(cached['times'][-1].item(), 80/24, places=5)

    def test_new_video_identity_records_the_actual_time_and_source(self):
        item = inputs.identity(self.plan, self.cases[599])
        self.assertEqual(item['seed'], 641)
        self.assertEqual(item['fps'], 16)
        self.assertEqual(item['checkpoint_step'], 400)
        self.assertEqual(item['model_source'], str(self.source.resolve()))
        self.assertEqual(self.plan['last_frame_seconds'], 5.)
        self.assertEqual(self.plan['exported_video_seconds'], 81/16)
        self.assertEqual(item['time_conditioning'], self.plan['time_conditioning'])

    def test_aggregation_matches_real_completed600_and_hard_scores(self):
        original = inputs.read(inputs.REFERENCE/'outputs/r20it2_prophy600/scores.json')
        rows = original['cases']
        whole = inputs.aggregate(rows)
        hard = inputs.aggregate([r for r in rows if str(r['is_hard']) == '1'])
        for key, value in whole.items():
            if key in original['summary']:
                self.assertAlmostEqual(value, original['summary'][key])
        for key, value in hard.items():
            if key in original['hard']:
                self.assertAlmostEqual(value, original['hard'][key])
        self.assertEqual(whole['count'], 600)
        self.assertEqual(hard['count'], 180)

    def test_same_official_score_parser_including_zero_fallback(self):
        path = inputs.REFERENCE/'common.py'
        spec = importlib.util.spec_from_file_location('existing_official_parser', path)
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        self.assertEqual(official.physvid_score('four'), 4)
        self.assertEqual(official.physvid_score('1'), 1)
        self.assertEqual(official.physvid_score('unparsed'), 0)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ExistingBenchmarkChecks))
    report = dict(tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        passed=result.wasSuccessful(), scope='CPU actual protocol/cache/aggregation checks only',
        model_loaded=False, gpu_used=False, submitted=False, generated=False, scored=False)
    inputs.save(ROOT/'experiments/physical_content_r20i11/reports/benchmark600_input_checks.json', report)
    raise SystemExit(0 if result.wasSuccessful() else 1)
