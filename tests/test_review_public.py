"""Software guards for the fixed two-checkpoint public review protocol."""
import hashlib
import json

import pytest

from synthetic.review import CONFIG, prepare_bundles, publish


def test_public_protocol_pins_only_default_and_selected_synthetic_checkpoint():
    config = json.loads(CONFIG.read_text())
    assert [m['label'] for m in config['models']] == ['default', 'synthetic']
    assert config['models'][0]['relative_bundle'].startswith('R.119/scratch/')
    assert config['models'][1]['relative_bundle'].startswith('R.120/pretrain/')
    assert config['windows']['origins'] == 3013
    assert config['windows']['input_steps'] == 288


def test_public_review_rejects_wrong_checkpoint_before_loading_it(tmp_path):
    folder = tmp_path / 'selected'
    folder.mkdir()
    (folder / 'best_model.pt').write_bytes(b'wrong selected checkpoint')
    config = {'models': [{'relative_bundle': 'selected', 'bundle_sha256': {
        'best_model.pt': hashlib.sha256(b'correct selected checkpoint').hexdigest()}}]}
    with pytest.raises(ValueError, match='Checkpoint hash mismatch'):
        prepare_bundles(config, tmp_path)


def test_public_report_rejects_a_multimodel_comparison(tmp_path):
    (tmp_path / 'comparison.json').write_text(json.dumps([
        {'label': 'default'}, {'label': 'synthetic'}, {'label': 'extra_model'}]))
    with pytest.raises(ValueError, match='exactly'):
        publish({}, tmp_path, tmp_path / 'report')
