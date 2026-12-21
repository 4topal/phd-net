from __future__ import annotations

import pytest

from phdnet import paths

ENV_VARS = (
    "PHD_NET_DATASETS", "PHD_NET_FFPP", "PHD_NET_CELEBDF",
    "PHD_NET_PROCESSED_V3", "PHD_NET_OUTPUTS_V3",
)

GETTERS = {
    "datasets_root": "get_datasets_root",
    "ffpp_root": "get_ffpp_root",
    "celebdf_root": "get_celebdf_root",
    "dfdc_root": "get_dfdc_root",
    "wilddeepfake_root": "get_wilddeepfake_root",
    "ffiw_root": "get_ffiw_root",
    "dolos_root": "get_dolos_root",
    "df40_root": "get_df40_root",
    "deepfakebench_jsons_root": "get_deepfakebench_jsons_root",
    "processed_root": "get_processed_v3_root",
    "outputs_root": "get_outputs_v3_root",
}


@pytest.fixture
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _assert_same(reference):
    for new_name, old_name in GETTERS.items():
        assert getattr(paths, new_name)() == getattr(reference, old_name)(), new_name
    assert paths.project_root() == reference.PROJECT_ROOT


def test_no_env(clean_env, reference):
    _assert_same(reference("config_v3"))


@pytest.mark.parametrize("var", ENV_VARS)
def test_each_env_var(clean_env, reference, tmp_path, var):
    clean_env.setenv(var, str(tmp_path))
    _assert_same(reference("config_v3"))


def test_all_env_vars(clean_env, reference, tmp_path):
    for i, var in enumerate(ENV_VARS):
        (tmp_path / str(i)).mkdir()
        clean_env.setenv(var, str(tmp_path / str(i)))
    _assert_same(reference("config_v3"))


@pytest.mark.parametrize("folder", ["FF_Dataset", "ffpp", "celebdf_v2", "celebdf"])
def test_candidate_folder_alone(clean_env, reference, tmp_path, folder):
    (tmp_path / folder).mkdir()
    clean_env.setenv("PHD_NET_DATASETS", str(tmp_path))
    _assert_same(reference("config_v3"))


@pytest.mark.parametrize("folders", [("FF_Dataset", "ffpp"), ("celebdf_v2", "celebdf")])
def test_candidate_priority(clean_env, reference, tmp_path, folders):
    for folder in folders:
        (tmp_path / folder).mkdir()
    clean_env.setenv("PHD_NET_DATASETS", str(tmp_path))
    _assert_same(reference("config_v3"))


def test_relative_and_tilde_env(clean_env, reference, tmp_path):
    clean_env.chdir(tmp_path)
    clean_env.setenv("PHD_NET_FFPP", "rel/ffpp")
    clean_env.setenv("PHD_NET_OUTPUTS_V3", "~/outs")
    _assert_same(reference("config_v3"))


def test_project_paths_snapshot(clean_env):
    snap = paths.ProjectPaths.from_env()
    assert snap.ffpp == paths.ffpp_root()
    assert snap.outputs == paths.outputs_root()
