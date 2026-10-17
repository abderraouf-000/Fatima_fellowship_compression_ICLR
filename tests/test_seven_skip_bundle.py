import copy
from unittest.mock import patch
from tests.test_domain_bundle import BundleTests, Tokenizer
from scripts.lfm_domain_bundle import build_bundle
from scripts.lfm_skip_matched import parse_skipped
from src.mixed_domain_pruning.artifacts import save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash


class SkipBundleTests(BundleTests):
    def setUp(self):
        super().setUp()
        self.manifest = {'domains': {'science': {
            'prepared_sha256': canonical_hash(self.prepared),
            'statistics_sha256': canonical_hash({}), 'masks_sha256': canonical_hash({})}},
            'original_protocol_sha256': canonical_hash(self.config),
            'conditions': self.config['conditions'],
            'generation_prompt_override': 'skip_thinking_input_prefill'}
        self.manifest_hash = canonical_hash(self.manifest)
        self.artifacts['phase_manifest.json'] = copy.deepcopy(self.manifest)
        self.artifacts['runtime.json']['source_files'] = {
            'scripts/check_lfm_seven_skip.py': 'aa262c581065ee97ce44c71fc266047893ccaf37ce73e94cec01601182850254'}
        for name, value in self.artifacts.items():
            if name.startswith('prompt_'):
                value['rendered'] += '</think>\n'
            if name.startswith('response_'):
                value.update(reasoning_end_prefilled=True, extraction_boundary_source='input_prefill',
                             phase_manifest_sha256=self.manifest_hash, masks_sha256=canonical_hash({}))
                value['parsed'] = parse_skipped(value['raw_text'], value['stop_reason'])

    def build(self):
        for name, value in self.artifacts.items():
            save_checkpoint(self.root/name, value)
        with patch('scripts.lfm_domain_bundle.verify_prepared'), patch('scripts.lfm_domain_bundle.verify_scoring'), patch('scripts.lfm_domain_bundle.SKIP_PHASE_SHA256', self.manifest_hash):
            return build_bundle(self.root, self.prepared, self.config, self.launch, Tokenizer(), skip_manifest=self.manifest)

    def test_prefill_flag_required(self):
        self.artifacts['response_00_unpruned.json']['reasoning_end_prefilled'] = False
        with self.assertRaises(ValueError): self.build()

    def test_phase_binding_required(self):
        self.artifacts['response_00_reap.json']['phase_manifest_sha256'] = 'wrong'
        with self.assertRaises(ValueError): self.build()

    def test_only_exact_helper_allowed(self):
        self.artifacts['runtime.json']['source_files']['scripts/check_lfm_seven_skip.py'] = 'wrong'
        with self.assertRaises(ValueError): self.build()

    def test_calibration_binding_required(self):
        self.artifacts['statistics.json'] = {'changed': True}
        with self.assertRaises(ValueError): self.build()

    def test_native_prompt_refused(self):
        self.artifacts['prompt_00.json']['rendered'] = 'Q0<think>'
        with self.assertRaises(ValueError): self.build()

    def test_manifest_tamper_refused(self):
        self.manifest['generation_prompt_override'] = 'changed'
        with self.assertRaises(ValueError): self.build()
