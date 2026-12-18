"""Deep project-actions tests: malformed files, presets, save dialog flow (§17)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QFileDialog

from pic_utils.pipeline.model import Pipeline, RunConfig
from pic_utils.ui.lab.project_actions import (
    PRESET_FORMAT,
    PRESET_VERSION,
    PROJECT_FORMAT,
    PROJECT_SUFFIX,
    ProjectActions,
    ProjectData,
    ProjectFileError,
    load_preset,
    load_preset_pipeline,
    load_project,
    missing_files,
    preset_names,
    save_preset,
    save_project,
    shipped_preset_paths,
)


@pytest.fixture
def source_png(tmp_path: Path) -> Path:
    path = tmp_path / "images" / "photo.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))
    return path


@pytest.fixture
def project_data(source_png: Path) -> ProjectData:
    pipeline = Pipeline.from_dict(
        {"steps": [{"id": "a", "block": "channel_permute", "params": {"order": "bgr"}}]}
    )
    return ProjectData(
        sources=(source_png,),
        second_image=None,
        pipeline=pipeline,
        run=RunConfig(mode="grid", batch_size=8, master_seed=7),
    )


def _payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "format": PROJECT_FORMAT,
        "version": 1,
        "sources": [],
        "second_image": None,
        "pipeline": {"steps": []},
        "run": {},
    }
    payload.update(overrides)
    return payload


def _write_project(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestLoadProjectValidation:
    def test_non_object_payload_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "list.puproject"
        path.write_text(json.dumps([1, 2]), encoding="utf-8")
        with pytest.raises(ProjectFileError, match="must be a JSON object"):
            load_project(path)

    def test_sources_must_be_a_list(self, tmp_path: Path) -> None:
        path = _write_project(tmp_path / "p.puproject", _payload(sources="photo.png"))
        with pytest.raises(ProjectFileError, match="'sources' must be a list"):
            load_project(path)

    def test_sources_must_be_strings(self, tmp_path: Path) -> None:
        path = _write_project(tmp_path / "p.puproject", _payload(sources=[42]))
        with pytest.raises(ProjectFileError, match="'sources' must be a list"):
            load_project(path)

    def test_second_image_must_be_string_or_null(self, tmp_path: Path) -> None:
        path = _write_project(tmp_path / "p.puproject", _payload(second_image=7))
        with pytest.raises(ProjectFileError, match="'second_image' must be"):
            load_project(path)

    def test_malformed_pipeline_rejected(self, tmp_path: Path) -> None:
        path = _write_project(tmp_path / "p.puproject", _payload(pipeline={"steps": "nope"}))
        with pytest.raises(ProjectFileError, match="steps"):
            load_project(path)

    def test_run_must_be_an_object(self, tmp_path: Path) -> None:
        path = _write_project(tmp_path / "p.puproject", _payload(run=[]))
        with pytest.raises(ProjectFileError, match="'run' must be an object"):
            load_project(path)

    def test_wrong_format_rejected(self, tmp_path: Path) -> None:
        path = _write_project(tmp_path / "bad.puproject", _payload(format="something.else"))
        with pytest.raises(ProjectFileError, match="format must be"):
            load_project(path)

    def test_unsupported_version_rejected(self, tmp_path: Path) -> None:
        path = _write_project(tmp_path / "future.puproject", _payload(version=99))
        with pytest.raises(ProjectFileError, match="unsupported project version"):
            load_project(path)

    def test_non_int_version_rejected(self, tmp_path: Path) -> None:
        path = _write_project(tmp_path / "strver.puproject", _payload(version="1"))
        with pytest.raises(ProjectFileError, match="unsupported project version"):
            load_project(path)

    def test_unreadable_project_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ProjectFileError, match="cannot read"):
            load_project(tmp_path / "missing.puproject")

    def test_axes_and_sampled_are_parsed(self, tmp_path: Path) -> None:
        payload = _payload(
            run={
                "mode": "random",
                "batch_size": 4,
                "random_samples": 6,
                "master_seed": 11,
                "axes": [
                    {"step_id": "a", "param": "order", "values": ["bgr", "rgb"]},
                    "not-a-dict",
                    {"step_id": "a", "param": "x", "values": "not-a-list"},
                ],
                "sampled": [
                    {"step_id": "a", "param": "order"},
                    "not-a-dict",
                ],
            }
        )
        data = load_project(_write_project(tmp_path / "p.puproject", payload))
        assert data.run.mode == "random"
        assert data.run.batch_size == 4
        assert data.run.random_samples == 6
        assert data.run.master_seed == 11
        assert list(data.run.axes) == [("a", "order", ("bgr", "rgb"))]
        assert data.run.sampled == (("a", "order"),)

    def test_relative_source_resolves_against_project_dir(self, tmp_path: Path) -> None:
        payload = _payload(sources=["images/photo.png"])
        data = load_project(_write_project(tmp_path / "p.puproject", payload))
        assert data.sources == (tmp_path / "images" / "photo.png",)


class TestMissingFiles:
    def test_second_image_missing_is_listed(
        self, tmp_path: Path, project_data: ProjectData
    ) -> None:
        data = ProjectData(
            sources=(),
            second_image=tmp_path / "gone.png",
            pipeline=project_data.pipeline,
            run=project_data.run,
        )
        assert missing_files(data) == [tmp_path / "gone.png"]


class TestPresetValidation:
    def test_save_preset_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "presets" / "mine.json"
        save_preset(path, "params", "Mine", {"block": "segment", "params": {"low": 1}})
        document = load_preset(path)
        assert document == {
            "format": PRESET_FORMAT,
            "version": PRESET_VERSION,
            "kind": "params",
            "name": "Mine",
            "block": "segment",
            "params": {"low": 1},
        }

    def test_shipped_presets_exist(self) -> None:
        paths = shipped_preset_paths()
        assert paths
        assert all(path.suffix == ".json" for path in paths)

    def test_load_preset_unreadable_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ProjectFileError, match="cannot read"):
            load_preset(tmp_path / "missing.json")

    def test_load_preset_wrong_format_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "x.json"
        path.write_text(json.dumps({"format": "something.else"}), encoding="utf-8")
        with pytest.raises(ProjectFileError, match="format must be"):
            load_preset(path)

    def test_load_preset_pipeline_requires_pipeline_kind(self, tmp_path: Path) -> None:
        path = tmp_path / "params.json"
        save_preset(path, "params", "P", {"block": "segment", "params": {}})
        with pytest.raises(ProjectFileError, match="kind must be 'pipeline'"):
            load_preset_pipeline(path)

    def test_load_preset_rejects_non_json(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.json"
        path.write_text("{oops", encoding="utf-8")
        with pytest.raises(ProjectFileError, match="cannot read"):
            load_preset(path)

    def test_load_preset_rejects_newer_version(self, tmp_path: Path) -> None:
        path = tmp_path / "future.json"
        path.write_text(json.dumps({"format": PRESET_FORMAT, "version": 99}), encoding="utf-8")
        with pytest.raises(ProjectFileError, match="unsupported preset version"):
            load_preset(path)

    def test_load_preset_rejects_non_int_version(self, tmp_path: Path) -> None:
        path = tmp_path / "strver.json"
        path.write_text(json.dumps({"format": PRESET_FORMAT, "version": "1"}), encoding="utf-8")
        with pytest.raises(ProjectFileError, match="unsupported preset version"):
            load_preset(path)

    def test_load_preset_pipeline_rejects_malformed_pipeline(self, tmp_path: Path) -> None:
        path = tmp_path / "p.json"
        path.write_text(
            json.dumps(
                {
                    "format": PRESET_FORMAT,
                    "version": 1,
                    "kind": "pipeline",
                    "pipeline": {"steps": 42},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ProjectFileError, match="steps"):
            load_preset_pipeline(path)


class TestPresetNames:
    def test_missing_folder_yields_no_names(self, tmp_path: Path) -> None:
        assert preset_names(tmp_path / "no-such-folder", "pipeline") == []

    def test_lists_only_matching_kind(self, tmp_path: Path) -> None:
        folder = tmp_path / "presets"
        folder.mkdir()
        for filename, kind, name in (
            ("a.json", "pipeline", "A pipeline"),
            ("b.json", "pipeline", "B pipeline"),
            ("c.json", "params", "C params"),
        ):
            path = folder / filename
            path.write_text(
                json.dumps({"format": PRESET_FORMAT, "version": 1, "kind": kind, "name": name}),
                encoding="utf-8",
            )
        (folder / "broken.json").write_text("{oops", encoding="utf-8")
        assert preset_names(folder, "pipeline") == ["A pipeline", "B pipeline"]
        assert preset_names(folder, "params") == ["C params"]

    def test_falls_back_to_file_stem_without_name(self, tmp_path: Path) -> None:
        folder = tmp_path / "presets"
        folder.mkdir()
        (folder / "anon.json").write_text(
            json.dumps({"format": PRESET_FORMAT, "version": 1, "kind": "pipeline"}),
            encoding="utf-8",
        )
        assert preset_names(folder, "pipeline") == ["anon"]


class TestProjectActionsLoadRelink:
    def _project_with_missing_source(
        self, tmp_path: Path, project_data: ProjectData
    ) -> tuple[Path, Path]:
        missing = tmp_path / "gone.png"
        data = ProjectData(
            sources=(missing,),
            second_image=None,
            pipeline=project_data.pipeline,
            run=project_data.run,
        )
        path = tmp_path / "p.puproject"
        save_project(path, data)
        return path, missing

    def test_load_remaps_missing_files(
        self,
        tmp_path: Path,
        project_data: ProjectData,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path, missing = self._project_with_missing_source(tmp_path, project_data)
        replacement = tmp_path / "found.png"
        cv2.imwrite(str(replacement), np.zeros((4, 4, 3), dtype=np.uint8))

        class AcceptedDialog:
            DialogCode = QDialog.DialogCode

            def __init__(self, missing_list: list, parent: object = None) -> None:
                self._missing = missing_list

            def exec(self) -> int:
                return QDialog.DialogCode.Accepted

            def remapping(self) -> dict[Path, Path]:
                return {missing: replacement}

        import pic_utils.ui.lab.project_actions as pa

        monkeypatch.setattr(pa, "RelinkDialog", AcceptedDialog)
        actions = ProjectActions()
        loaded_projects: list[object] = []
        actions.project_loaded.connect(loaded_projects.append)
        loaded = actions.load(path)
        assert loaded is not None
        assert loaded.sources == (replacement,)
        assert loaded_projects == [loaded]
        assert actions.path == path

    def test_load_returns_none_when_relink_rejected(
        self,
        tmp_path: Path,
        project_data: ProjectData,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path, _missing = self._project_with_missing_source(tmp_path, project_data)

        class RejectedDialog:
            DialogCode = QDialog.DialogCode

            def __init__(self, missing_list: list, parent: object = None) -> None:
                pass

            def exec(self) -> int:
                return QDialog.DialogCode.Rejected

            def remapping(self) -> dict:
                return {}

        import pic_utils.ui.lab.project_actions as pa

        monkeypatch.setattr(pa, "RelinkDialog", RejectedDialog)
        actions = ProjectActions()
        loaded_projects: list[object] = []
        actions.project_loaded.connect(loaded_projects.append)
        assert actions.load(path) is None
        assert loaded_projects == []
        assert actions.path is None


class TestProjectActionsSave:
    def _install_dialog(
        self, monkeypatch: pytest.MonkeyPatch, chosen: str
    ) -> list[tuple[object, ...]]:
        calls: list[tuple[object, ...]] = []

        def fake_get_save_file_name(*args: object, **kwargs: object) -> tuple[str, str]:
            calls.append(args)
            return (chosen, "")

        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake_get_save_file_name))
        return calls

    def test_save_asks_for_path_then_saves(
        self,
        tmp_path: Path,
        project_data: ProjectData,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        target = tmp_path / "proj.puproject"
        calls = self._install_dialog(monkeypatch, str(target))
        actions = ProjectActions()
        saved: list[Path] = []
        actions.project_saved.connect(saved.append)
        result = actions.save(project_data)
        assert result == target
        assert target.is_file()
        assert saved == [target]
        assert actions.path == target
        assert len(calls) == 1
        # A second save reuses the path without asking again.
        assert actions.save(project_data) == target
        assert len(calls) == 1

    def test_save_appends_suffix_when_missing(
        self, tmp_path: Path, project_data: ProjectData, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install_dialog(monkeypatch, str(tmp_path / "plain"))
        actions = ProjectActions()
        result = actions.save(project_data)
        assert result == tmp_path / ("plain" + PROJECT_SUFFIX)
        assert result.is_file()

    def test_save_keeps_existing_suffix(
        self, tmp_path: Path, project_data: ProjectData, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install_dialog(monkeypatch, str(tmp_path / "weird.zip"))
        actions = ProjectActions()
        result = actions.save(project_data)
        assert result == tmp_path / "weird.zip"
        assert result.is_file()

    def test_save_cancelled_returns_none(
        self, project_data: ProjectData, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install_dialog(monkeypatch, "")
        actions = ProjectActions()
        saved: list[Path] = []
        actions.project_saved.connect(saved.append)
        assert actions.save(project_data) is None
        assert saved == []
        assert actions.path is None

    def test_save_as_switches_target(
        self, tmp_path: Path, project_data: ProjectData, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first = tmp_path / "one.puproject"
        second = tmp_path / "two.puproject"
        self._install_dialog(monkeypatch, str(first))
        actions = ProjectActions()
        assert actions.save(project_data) == first
        self._install_dialog(monkeypatch, str(second))
        result = actions.save_as(project_data)
        assert result == second
        assert second.is_file()
        assert actions.path == second
        # Subsequent plain saves go to the new path without a dialog.
        assert actions.save(project_data) == second
        assert first.is_file() and second.is_file()

    def test_save_creates_parent_folders(
        self, tmp_path: Path, project_data: ProjectData, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "deep" / "nested" / "p.puproject"
        self._install_dialog(monkeypatch, str(target))
        actions = ProjectActions()
        assert actions.save(project_data) == target
        assert target.is_file()

    def test_saved_project_loads_back(
        self, tmp_path: Path, project_data: ProjectData, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "p.puproject"
        self._install_dialog(monkeypatch, str(target))
        actions = ProjectActions()
        actions.save(project_data)
        loaded = actions.load(target)
        assert loaded.sources == project_data.sources
        assert loaded.second_image is None
        assert loaded.pipeline == project_data.pipeline
        assert (loaded.run.mode, loaded.run.batch_size, loaded.run.master_seed) == ("grid", 8, 7)
        assert list(loaded.run.axes) == list(project_data.run.axes)
        assert loaded.run.sampled == project_data.run.sampled
