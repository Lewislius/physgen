"""IO and dispatcher fixtures only: no generation or measured benchmark scores."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


worker = module('it11_aux_worker_test', HERE / 'tools/early_evaluation_worker.py')
dispatcher = module('it11_aux_dispatch_test', HERE / 'tools/follow_early_evaluation.py')


class HandoffChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry = worker.read(HERE / 'submissions/latest_formal.json')
        cls.source = Path(registry['source'])
        cls.cfg = worker.read(registry['config'])
        cls.infer, cls.inputs, _ = worker.production_api(cls.source)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='it11_aux_IO_fixture_')
        self.root = Path(self.temporary.name)
        self.run = self.root / 'run'
        cfg = copy.deepcopy(self.cfg)
        cfg['paths']['run_dir'] = str(self.run)
        checkpoint = self.run / 'step0400.pt'  # Identity only; no checkpoint is created.
        reference, cases = self.inputs.protocol('videophy60')
        self.full = self.inputs.make_plan(cfg, reference, cases, checkpoint,
                                         'videophy60', 'normal', checkpoint_step=400)
        reference, extra = self.inputs.protocol('videophy60', list(worker.EXTRA20))
        self.partial = self.inputs.make_plan(cfg, reference, extra, checkpoint,
                                            'videophy60', 'normal', checkpoint_step=400)
        self.staging = self.run / 'evaluation/aux_extension'
        self.main40 = self.run / 'evaluation/videophy40'
        self.target = self.run / 'evaluation/videophy60'
        self.make_cases(self.staging, self.partial)
        worker.write(self.staging / 'manifest.json', self.partial)
        worker.write(self.staging / 'scores.json', dict(
            cases=[dict(id=case['id'], caption=case['caption'], sa=3, pc=4)
                   for case in self.partial['cases']], summary=dict(count=20),
            fixture_only=True))
        worker.write(self.staging / 'generation_status.json',
                     dict(status='completed', count=20, fixture_only=True))

    def tearDown(self):
        self.temporary.cleanup()

    def make_cases(self, output, plan):
        for case in plan['cases']:
            folder = output / 'cases' / case['id']
            folder.mkdir(parents=True)
            (folder / 'planned.mp4').write_bytes(b'IO FIXTURE ONLY, NOT A VIDEO')
            worker.write(folder / 'planned.json', self.infer.case_identity(plan, case, None))
            for task, score in (('sa', 3), ('pc', 4)):
                worker.write(folder / f'planned.{task}.json',
                    dict(case_id=case['id'], task=task, score=score, raw='fixture'))

    def test_future_first40_links_cannot_be_mistaken_for_complete60(self):
        worker.prepare_extension(self.staging, self.full, self.main40)
        self.assertFalse((self.staging / 'scores.json').exists())
        self.assertFalse((self.staging / 'generation_status.json').exists())
        self.assertEqual(worker.read(self.staging / 'manifest.json'), self.full)
        self.assertEqual(len(worker.read(self.staging / 'extension20_scores.json')['cases']), 20)
        self.assertTrue((self.staging / 'cases/VP001').is_symlink())
        self.assertFalse((self.staging / 'cases/VP001').exists())
        evaluate = module('it11_frozen_eval_fixture', self.source /
                          'experiments/physical_content_r20i11/evaluate.py')
        self.assertIsNone(evaluate.completed_rows(self.staging, self.full))

    def test_main_reuse_accepts_all40_links_and_exact60_identities(self):
        worker.prepare_extension(self.staging, self.full, self.main40)
        self.assertTrue(worker.publish(self.staging, self.target))
        reference, first = self.inputs.protocol('videophy40')
        first_plan = dict(self.full, cases=first, suite='videophy40')
        self.make_cases(self.main40, first_plan)
        from experiments.physical_content_r20i7.evaluate_run import reuse_first40
        reuse_first40(self.run / 'evaluation')
        for case in self.full['cases']:
            self.assertTrue(self.infer.completed_video(
                self.target / 'cases' / case['id'] / 'planned.mp4',
                self.infer.case_identity(self.full, case, None)))
        evaluate = module('it11_frozen_eval_complete_fixture', self.source /
                          'experiments/physical_content_r20i11/evaluate.py')
        self.assertEqual(len(evaluate.completed_rows(self.target, self.full)), 60)
        self.assertFalse((self.target / 'scores.json').exists())

    def test_handoff_restart_restores_only_the_real20_protocol(self):
        worker.prepare_extension(self.staging, self.full, self.main40)
        worker.restore_extension_staging(self.staging, self.partial, self.full)
        self.assertEqual(worker.read(self.staging / 'manifest.json'), self.partial)
        self.assertEqual(len(worker.read(self.staging / 'scores.json')['cases']), 20)
        worker.prepare_extension(self.staging, self.full, self.main40)
        self.assertEqual(worker.read(self.staging / 'manifest.json'), self.full)
        self.assertFalse((self.staging / 'scores.json').exists())

    def test_partial_metadata_move_can_be_resumed(self):
        (self.staging / 'manifest.json').replace(self.staging / 'extension20_manifest.json')
        worker.restore_extension_staging(self.staging, self.partial, self.full)
        worker.prepare_extension(self.staging, self.full, self.main40)
        self.assertTrue(worker.publish(self.staging, self.target))

    def test_started_canonical_control_is_not_replaced(self):
        self.target.mkdir(parents=True)
        worker.write(self.target / 'main_owner.json', dict(owner='main'))
        self.assertFalse(worker.publish(self.staging, self.target))
        self.assertEqual(worker.read(self.target / 'main_owner.json'), dict(owner='main'))
        self.assertTrue((self.staging / 'scores.json').is_file())

    def test_wrong_extension_cases_are_rejected_before_relabeling(self):
        wrong = worker.read(self.staging / 'manifest.json')
        wrong['cases'][0]['id'] = 'VP040'
        worker.write(self.staging / 'manifest.json', wrong)
        with self.assertRaises(ValueError):
            worker.prepare_extension(self.staging, self.full, self.main40)
        self.assertTrue((self.staging / 'scores.json').exists())
        self.assertFalse(self.target.exists())


class DispatcherChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='it11_aux_dispatch_fixture_')
        self.root = Path(self.temporary.name)
        self.registry = self.root / 'registry.json'
        self.training = self.root / 'training.json'
        worker.write(self.training, dict(user_authorized=True, run_dir=str(self.root / 'run'),
                                         source=str(self.root / 'source')))
        groups = {'extension20': ['normal20'], 'off_swap': ['off', 'reasoning_swapped'],
                  'mean_context': ['source_mean_values', 'physical_video_context_off'],
                  'ffn': ['physical_ffn_off']}
        workers = []
        for index, (group, tasks) in enumerate(groups.items()):
            directory = self.root / group
            directory.mkdir()
            workers.append(dict(group=group, tasks=tasks, slots=1, resource_pool='ada-48g',
                yaml=str(directory / 'job.yaml'), empty_context=str(directory / 'context'),
                experiment_id=100 + index, status='submitted'))
        worker.write(self.registry, dict(training_registry=str(self.training),
            run_dir=str(self.root / 'run'), source=str(self.root / 'source'),
            maximum_auxiliary_gpus=4, workers=workers))
        self.ready = mock.patch.object(dispatcher, 'readiness', return_value=None)
        self.ready.start()

    def tearDown(self):
        self.ready.stop()
        self.temporary.cleanup()

    @staticmethod
    def running(*arguments, **unused):
        if arguments[:2] != ('experiment', 'describe'):
            raise AssertionError('No experiment may be created in this observation')
        return json.dumps(dict(experiment=dict(state='STATE_RUNNING')))

    def test_observation_timeout_preserves_all_live_handles(self):
        with mock.patch.object(dispatcher, 'cli', side_effect=TimeoutError('fixture timeout')):
            result = dispatcher.observe(self.registry)
        self.assertFalse(result['terminal'])
        self.assertTrue(all(item['status'] == 'observation_unknown' for item in result['workers']))
        with mock.patch.object(dispatcher, 'cli', side_effect=self.running):
            dispatcher.observe(self.registry)
        self.assertEqual([item['experiment_id'] for item in worker.read(self.registry)['workers']],
                         [100, 101, 102, 103])

    def test_registered_create_is_adopted_without_duplicate_submission(self):
        record = worker.read(self.registry)
        record['workers'][0].pop('experiment_id')
        worker.write(self.registry, record)
        worker.write(self.root / 'extension20/create_pending.json',
                     dict(status='registered', experiment_id=900))
        with mock.patch.object(dispatcher, 'cli', side_effect=self.running):
            dispatcher.observe(self.registry)
            dispatcher.observe(self.registry)
        self.assertEqual(worker.read(self.registry)['workers'][0]['experiment_id'], 900)

    def test_uncertain_create_stays_unresolved_even_when_canonical_work_exists(self):
        record = worker.read(self.registry)
        record['workers'][0].pop('experiment_id')
        worker.write(self.registry, record)
        worker.write(self.root / 'extension20/create_pending.json', dict(status='submission_pending'))
        (self.root / 'run/evaluation/videophy60').mkdir(parents=True)
        for item in record['workers'][1:]:
            worker.write(self.root / 'run/evaluation/early_final400' /
                f"{item['group']}_status.json", dict(status='completed', experiment_id=item['experiment_id']))
        with mock.patch.object(dispatcher, 'cli', return_value=json.dumps(
                dict(experiment=dict(state='STATE_COMPLETED')))):
            result = dispatcher.observe(self.registry)
        self.assertFalse(result['terminal'])
        self.assertTrue(result['requires_review'])
        self.assertEqual(worker.read(self.registry)['workers'][0]['status'],
                         'uncertain_create_requires_reconciliation')

    def test_replacement_reports_new_handle_as_queued_not_old_terminal_state(self):
        record = worker.read(self.registry)
        item = record['workers'][0]
        worker.write(self.root / 'run/evaluation/early_final400/extension20_status.json',
            dict(status='preload_gpu_rejected', experiment_id=100, model_loaded=False))

        def remote(*arguments, **unused):
            if arguments[:2] == ('experiment', 'create'):
                return 'Created experiment 900'
            state = 'STATE_COMPLETED' if str(arguments[2]) == '100' else 'STATE_RUNNING'
            return json.dumps(dict(experiment=dict(state=state)))

        with mock.patch.object(dispatcher, 'cli', side_effect=remote):
            result = dispatcher.observe(self.registry)
        current = worker.read(self.registry)['workers'][0]
        self.assertEqual(current['experiment_id'], 900)
        self.assertEqual(current['state'], 'STATE_QUEUED')
        self.assertFalse(current['terminal'])
        self.assertEqual(result['workers'][0]['state'], 'STATE_QUEUED')
        self.assertEqual(result['workers'][0]['previous_observation']['experiment_id'], 100)


if __name__ == '__main__':
    unittest.main(verbosity=2)
