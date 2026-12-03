"""Config loader, graph builder and doctor tests. No ComfyUI, GPU or network."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from vsk.core import (
    ConfigError, build_graph, build_project, doctor, list_projects, list_recipes,
    load_project, load_qa, load_recipe, load_registry, resolve_path,
)

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ("ltx25_distilled", "pika_h3", "pika_h3_fl2va", "relayvsr_x2", "wan22_ti2v_5b")


class ConfigTests(unittest.TestCase):
    def test_recipe_catalog_and_offline_doctor(self):
        self.assertEqual(list_recipes(root=ROOT), RECIPES)
        with patch.object(socket, "socket", side_effect=AssertionError("network forbidden")):
            report = doctor(root=ROOT)
        self.assertEqual(report["network_calls"], 0)
        self.assertTrue(report["graph_sources_pinned"])
        self.assertEqual(report["recipes"], list(RECIPES))

    def test_exact_baseline_graph_equivalence_all_recipes(self):
        for name in RECIPES:
            with self.subTest(recipe=name):
                recipe = load_recipe(name, root=ROOT)
                source = ROOT / recipe["workflow"]["path"]
                raw = source.read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), recipe["workflow"]["sha256"])
                expected = json.loads(raw)
                actual = build_graph(name, root=ROOT)
                expected_seeded = json.loads(json.dumps(expected))
                self.assertEqual(len(actual), len(expected_seeded))
                self.assertEqual(set(actual), set(expected_seeded))

    def test_materialization_does_not_mutate_prior_graph(self):
        first = build_graph("pika_h3", root=ROOT)
        original = json.loads(json.dumps(first))
        second = build_graph("pika_h3", {"seed": 7654321}, root=ROOT)
        self.assertEqual(first, original)
        self.assertNotEqual(first, second)
        self.assertEqual(second["9"]["inputs"]["noise_seed"], 7654321)

    def test_pika_model_lora_and_dimensions_from_yaml(self):
        graph = build_graph("pika_h3",
                            {"model": "new-model.safetensors", "lora": "new-lora.safetensors",
                             "lora_strength": 0.75, "frames": 100, "width": 640, "height": 1152}, root=ROOT)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], "new-model.safetensors")
        self.assertEqual(graph["90"]["inputs"]["lora_name"], "new-lora.safetensors")
        self.assertEqual(graph["90"]["inputs"]["strength_model"], 0.75)
        self.assertEqual(graph["7"]["inputs"]["length"], 100)
        self.assertEqual((graph["7"]["inputs"]["width"], graph["7"]["inputs"]["height"]), (640, 1152))

    def test_wan22_and_pika_fl2va_and_relayvsr_from_yaml(self):
        w = build_graph("wan22_ti2v_5b", {"width": 480, "height": 864, "steps": 16, "prompt": "Test", "source_image": "a.png", "filename_prefix": "x"}, root=ROOT)
        self.assertEqual((w["7"]["inputs"]["width"], w["7"]["inputs"]["height"]), (480, 864))
        self.assertEqual(w["9"]["inputs"]["steps"], 16)
        self.assertEqual(w["4"]["inputs"]["text"], "Test")
        fl = build_graph("pika_h3_fl2va", {"source_image": "first.png", "last_image": "last.png", "prompt": "Turn", "filename_prefix": "y"}, root=ROOT)
        self.assertEqual((fl["6"]["inputs"]["image"], fl["16"]["inputs"]["image"]), ("first.png", "last.png"))
        vsr = build_graph("relayvsr_x2", {"source_video": "in.mp4", "detail": 0.9, "filename_prefix": "z"}, root=ROOT)
        self.assertEqual(vsr["1"]["inputs"]["file"], "in.mp4")
        self.assertEqual(vsr["11"]["inputs"]["detail"], 0.9)

    def test_ltx25_defaults_from_yaml(self):
        graph = build_graph("ltx25_distilled", {"source_image": "x.png", "prompt": "Harbor", "filename_prefix": "p"}, root=ROOT)
        self.assertEqual((graph["8"]["inputs"]["width"], graph["8"]["inputs"]["height"], graph["8"]["inputs"]["length"]), (544, 960, 121))
        self.assertEqual(graph["7"]["inputs"]["image"], "x.png")

    def test_sigma_steps_are_synchronized(self):
        with self.assertRaisesRegex(ConfigError, "Sigma schedule"):
            build_graph("pika_h3", {"steps": {"count": 7, "sigmas": "1.0, 0.9, 0.8, 0.7, 0.5, 0.2, 0.0"}}, root=ROOT)
        graph = build_graph("pika_h3", {"steps": {"count": 2, "sigmas": "1.0, 0.5, 0.0"}}, root=ROOT)
        self.assertEqual(graph["91"]["inputs"]["sigmas"], "1.0, 0.5, 0.0")

    def test_unrecognized_and_type_mismatch_fail_closed(self):
        with self.assertRaisesRegex(ConfigError, "Unknown recipe parameter"):
            build_graph("wan22_ti2v_5b", {"not_an_input": 5}, root=ROOT)
        with self.assertRaisesRegex(ConfigError, "Input type mismatch"):
            build_graph("wan22_ti2v_5b", {"seed": "zero"}, root=ROOT)
        with self.assertRaises(ConfigError):
            load_recipe("../tools", root=ROOT)

    def test_project_registry_qa_and_private_boundary(self):
        self.assertEqual(list_projects(root=ROOT), ("ad", "documentary", "explainer"))
        for name in list_projects(root=ROOT):
            with self.subTest(name=name):
                project = load_project(name, root=ROOT)
                self.assertEqual(project["root_key"], name)
                self.assertIn("character_masters", project["paths"])
                self.assertIn("output", project["paths"])
                self.assertEqual(project["qa"]["disposition"], "HOLD")
        self.assertIn("face_cosine_min", load_project("ad", root=ROOT)["qa"])
        self.assertIsNone(load_project("ad", root=ROOT)["qa"]["face_cosine_min"])
        self.assertEqual(len(load_registry("workflows", root=ROOT)["workflows"]), 5)
        self.assertEqual(load_qa(root=ROOT)["default_disposition"], "HOLD")
        self.assertIn("/local.yaml", (ROOT / "config/.gitignore").read_text())

    def test_every_example_project_builds_graphs_offline(self):
        expected = {"ad": {"hero_motion", "hero_transition", "hero_upscale"},
                    "explainer": {"backdrop"},
                    "documentary": {"establishing", "establishing_motion"}}
        with patch.object(socket, "socket", side_effect=AssertionError("network forbidden")):
            for name, steps in expected.items():
                graphs = build_project(name, root=ROOT)
                self.assertEqual(set(graphs), steps)
                for graph in graphs.values():
                    self.assertTrue(graph)

    def test_project_overrides_reach_the_graph(self):
        graphs = build_project("ad", root=ROOT)
        self.assertEqual(graphs["hero_motion"]["9"]["inputs"]["seed"], 101)
        self.assertEqual(graphs["hero_motion"]["6"]["inputs"]["image"], "ad_hero_still.png")
        self.assertEqual(graphs["hero_transition"]["16"]["inputs"]["image"], "ad_hero_end.png")

    def test_resolve_path_prefers_env_then_local_and_rejects_placeholders(self):
        local = {"tools": {"ffmpeg": "/opt/ffmpeg"}, "paths": {"x": "<set-me>"}}
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VSK_TOOLS_FFMPEG", None)
            self.assertEqual(resolve_path("tools.ffmpeg", local=local), Path("/opt/ffmpeg"))
            self.assertIsNone(resolve_path("paths.x", local=local))
            self.assertIsNone(resolve_path("paths.missing", local=local))
            os.environ["VSK_TOOLS_FFMPEG"] = "/env/ffmpeg"
            self.assertEqual(resolve_path("tools.ffmpeg", local=local), Path("/env/ffmpeg"))

    def _scratch(self):
        return tempfile.TemporaryDirectory(prefix="vsk_test_")

    def _fixture_root(self, temp: str, name="wan22_ti2v_5b"):
        root = Path(temp)
        recipe = load_recipe(name, root=ROOT)
        rel = Path(recipe["workflow"]["path"])
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / "config/recipes").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, root / rel)
        shutil.copy2(ROOT / f"config/recipes/{name}.yaml", root / f"config/recipes/{name}.yaml")
        return root, recipe, rel

    def test_modified_json_is_refused_by_sha_pin(self):
        with self._scratch() as tmp:
            root, _, rel = self._fixture_root(tmp)
            with (root / rel).open("ab") as file:
                file.write(b" ")
            with self.assertRaisesRegex(ConfigError, "SHA256 mismatch"):
                load_recipe("wan22_ti2v_5b", root=root)

    def test_replacement_workflow_requires_only_yaml_not_python_change(self):
        with self._scratch() as tmp:
            root, recipe, rel = self._fixture_root(tmp)
            replacement = root / "workflows/api/new_wan.api.json"
            new_graph = json.loads((root / rel).read_text(encoding="utf-8"))
            new_graph["9"]["inputs"]["seed"] = 123
            replacement.write_text(json.dumps(new_graph, ensure_ascii=False), encoding="utf-8")
            recipe["workflow"]["path"] = "workflows/api/new_wan.api.json"
            recipe["workflow"]["sha256"] = hashlib.sha256(replacement.read_bytes()).hexdigest()
            recipe["defaults"]["seed"] = 123
            (root / "config/recipes/wan22_ti2v_5b.yaml").write_text(
                yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False), encoding="utf-8")
            built = build_graph("wan22_ti2v_5b", root=root)
            self.assertEqual(built["9"]["inputs"]["seed"], 123)

    def test_path_escape_rejected(self):
        with self._scratch() as tmp:
            root, recipe, _ = self._fixture_root(tmp)
            recipe["workflow"]["path"] = "../../untrusted.api.json"
            (root / "config/recipes/wan22_ti2v_5b.yaml").write_text(
                yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_recipe("wan22_ti2v_5b", root=root)

    def test_yaml_unsafe_tag_rejected(self):
        with self._scratch() as tmp:
            root, _, _ = self._fixture_root(tmp)
            (root / "config/recipes/wan22_ti2v_5b.yaml").write_text(
                "!!python/object/apply:os.system ['echo never']\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_recipe("wan22_ti2v_5b", root=root)


if __name__ == "__main__":
    unittest.main()
