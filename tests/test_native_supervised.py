"""The non-episodic baseline path uses exactly the clean original-flow pools."""
import json
import numpy as np
import pytest
import torch
from hypertor.core.supervised_data import export_native_splits, native_tensor_dataset


def pool(n, prefix, multimodal):
    y = np.repeat([0, 5], n).astype(np.int64)
    b = np.tile(np.arange(1600, dtype=np.int64).astype(np.uint8), (len(y), 1))
    out = dict(bytes=b, labels=y, ids=np.asarray([f'{prefix}-{i}' for i in range(len(y))]))
    if multimodal:
        out.update(sizes=np.full((len(y), 20), 3000., np.float32),
                   intervals=np.full((len(y), 20), .5, np.float32))
    return out


@pytest.mark.parametrize('multimodal', [False, True])
def test_native_clean_split_and_input(tmp_path, multimodal):
    outer, test = pool(20, 'outer', multimodal), pool(5, 'test', multimodal)
    manifest = export_native_splits(tmp_path, outer, test, [0, 5], .1, 2026,
                                  'multimodal' if multimodal else 'bytes')
    assert [manifest['pools'][s]['count'] for s in ('train', 'valid', 'test')] == [36, 4, 10]
    ids = [set(manifest['pools'][s]['flow_ids']) for s in ('train', 'valid', 'test')]
    assert ids[0].isdisjoint(ids[1]) and ids[0].isdisjoint(ids[2]) and ids[1].isdisjoint(ids[2])
    assert set.union(*ids) == set(outer['ids']) | set(test['ids'])
    for name in ('train', 'valid', 'test'):
        ds = native_tensor_dataset(tmp_path / f'data-{name}.npz', multimodal, 20)
        assert set(ds.targets) == {0, 1}
        sample = ds[0]
        assert sample[0].shape == ((1, 1, 1600) if multimodal else (1, 40, 40))
        assert sample[0].flatten()[0].item() == -1
        assert sample[0].flatten()[255].item() == 1
        if multimodal:
            assert torch.equal(sample[1], torch.full((20,), 3000.))
            assert torch.equal(sample[2], torch.full((20,), .5))
    assert json.loads((tmp_path / 'split_manifest.json').read_text()) == manifest


def test_native_split_rejects_overlap(tmp_path):
    data = pool(20, 'shared', False)
    with pytest.raises(ValueError, match='overlap'):
        export_native_splits(tmp_path, data, data, [0, 5], .1, 2026, 'bytes')


@pytest.mark.parametrize('method', ['netmamba', 'netmambaplus'])
def test_supervised_named_pyenv_interpreter(monkeypatch, tmp_path, method):
    from scripts.run_supervised import resolve_model_python

    monkeypatch.setenv('PYENV_ROOT', str(tmp_path / 'pyenv'))
    monkeypatch.delenv('NETMAMBA_PYTHON', raising=False)
    monkeypatch.delenv('NETMAMBAPLUS_PYTHON', raising=False)
    other = 'NETMAMBAPLUS_PYTHON' if method == 'netmamba' else 'NETMAMBA_PYTHON'
    monkeypatch.setenv(other, '/wrong/env/bin/python')
    monkeypatch.setenv('PYTHON', '/poetry/bin/python')
    expected = tmp_path / 'pyenv' / 'versions' / method / 'bin/python'
    expected.parent.mkdir(parents=True)
    expected.symlink_to('/usr/bin/python3')
    assert resolve_model_python(method) == str(expected)
    monkeypatch.setenv(method.upper() + '_PYTHON', '/custom/bin/python')
    assert resolve_model_python(method) == '/custom/bin/python'
    assert resolve_model_python(method, '/explicit/bin/python') == '/explicit/bin/python'


def test_supervised_lexnet_uses_current_interpreter():
    import sys
    from scripts.run_supervised import resolve_model_python
    assert resolve_model_python('lexnet') == sys.executable


@pytest.mark.parametrize('method,launcher', [
    ('netmamba', 'NetMamba/run_netmamba_byte_all.sh'),
    ('netmambaplus', 'NetMambaPlus/run_netmambaplus_all.sh'),
])
def test_standalone_mamba_requires_its_named_pyenv(monkeypatch, tmp_path, method, launcher):
    import os
    import subprocess
    from pathlib import Path

    monkeypatch.setenv('PYENV_ROOT', str(tmp_path / 'pyenv'))
    monkeypatch.delenv('NETMAMBA_PYTHON', raising=False)
    monkeypatch.delenv('NETMAMBAPLUS_PYTHON', raising=False)
    monkeypatch.setenv('PYTHON', '/usr/bin/python3')
    other = 'NETMAMBAPLUS_PYTHON' if method == 'netmamba' else 'NETMAMBA_PYTHON'
    monkeypatch.setenv(other, '/usr/bin/python3')
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(['bash', str(root / 'data/exps' / launcher)], cwd=tmp_path,
                            env=os.environ.copy(), capture_output=True, text=True)
    assert result.returncode == 1
    assert str(tmp_path / 'pyenv' / 'versions' / method / 'bin/python') in result.stderr
    assert 'interpreter not found' in result.stderr


@pytest.mark.parametrize('dataset,relative', [
    ('cicdarknet', 'ISCX-Tor-NonTor-2017/TOR'),
    ('tcub', 'darknet-dataset-2020/tor'),
    ('safesurf2025', 'SafeSurf-Darknet-2025/Tor'),
    ('sc', 'SC/TOR'),
])
def test_supervised_resolves_dataset_without_explicit_pcap_dir(monkeypatch, tmp_path, dataset, relative):
    import sys
    from scripts import run_supervised

    root = tmp_path / 'project'
    expected = root / 'data/_traces/_raw' / relative
    expected.mkdir(parents=True)
    monkeypatch.setattr(run_supervised, 'ROOT', root)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['run_supervised.py', '--method', 'lexnet',
                        '--dataset', dataset, '--output-dir', str(tmp_path / 'output')])
    commands = []
    monkeypatch.setattr(run_supervised.subprocess, 'run', lambda cmd, **kwargs: commands.append(cmd))
    run_supervised.main()
    assert len(commands) == 1
    cmd = commands[0]
    assert cmd[cmd.index('--data-pcap-dir') + 1] == str(expected.resolve())
    command_file = tmp_path / 'output' / 'commands.sh'
    assert command_file.is_file()
    assert 'run_supervised.py' in command_file.read_text()


@pytest.mark.parametrize('explicit', [False, True])
def test_supervised_custom_pcap_root(monkeypatch, tmp_path, explicit):
    import sys
    from scripts import run_supervised

    data_root = tmp_path / 'external-data'
    expected = (tmp_path / 'custom-pcaps' if explicit else
                data_root / '_traces/_raw/SC/TOR')
    expected.mkdir(parents=True)
    args = ['run_supervised.py', '--method', 'lexnet', '--dataset', 'sc',
            '--data-root', str(data_root), '--output-dir', str(tmp_path / 'output')]
    if explicit:
        args += ['--data-pcap-dir', str(expected)]
    monkeypatch.setattr(sys, 'argv', args)
    commands = []
    monkeypatch.setattr(run_supervised.subprocess, 'run', lambda cmd, **kwargs: commands.append(cmd))
    run_supervised.main()
    cmd = commands[0]
    assert cmd[cmd.index('--data-pcap-dir') + 1] == str(expected.resolve())


def test_supervised_missing_pcap_root_reports_expected_path(monkeypatch, tmp_path, capsys):
    import sys
    from scripts import run_supervised

    monkeypatch.setattr(sys, 'argv', ['run_supervised.py', '--method', 'lexnet',
                        '--dataset', 'tcub', '--data-root', str(tmp_path),
                        '--output-dir', str(tmp_path / 'output')])
    with pytest.raises(SystemExit) as exc:
        run_supervised.main()
    assert exc.value.code == 2
    assert str(tmp_path / '_traces/_raw/darknet-dataset-2020/tor') in capsys.readouterr().err
