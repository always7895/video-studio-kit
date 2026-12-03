"""Configuration loader and CPU-only ComfyUI graph builder (never connects or submits)."""
import copy, hashlib, json, math, os, re
from pathlib import Path
from typing import Any, Mapping
import yaml

class ConfigError(ValueError): pass

_NAME, _ENC, _SHA, Root = re.compile(r"^[a-z0-9][a-z0-9_-]*$"), {"literal", "sigma_schedule"}, re.compile("[0-9a-f]{64}"), str | Path | None
_root = lambda root=None: (Path(r) if (r := (root if root is not None else os.environ.get("VSK_ROOT") or None)) is not None else Path(__file__).resolve().parents[2]).resolve()

def _no_links(path: Path, what: str) -> None:
    if any((p := Path(*path.parts[:i])).is_symlink() or p.is_junction() for i in range(1, len(path.parts) + 1)):
        raise ConfigError(f"Linked {what} path forbidden")

def _safe_file(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute(): raise ConfigError("A repository-relative path is required")
    _no_links(root / rel, "configuration/workflow")
    if not (cand := (root / rel).resolve()).is_relative_to(root): raise ConfigError("Path escapes the repository")
    if not cand.is_file(): raise ConfigError(f"Missing configuration/source file: {rel}")
    return cand

def _doc(src: Path | bytes, label: str) -> dict[str, Any]:
    try: doc = yaml.safe_load((src if isinstance(src, bytes) else src.read_bytes()).decode("utf-8-sig"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc: raise ConfigError(f"Could not load YAML: {label}") from exc
    if not isinstance(doc, dict) or type(doc.get("schema_version")) is not int or doc["schema_version"] != 1:
        raise ConfigError(f"Invalid YAML mapping or schema_version in {label}")
    return doc

def load_registry(name: str, *, root: Root = None) -> dict[str, Any]:
    if name not in {"models", "workflows"}: raise ConfigError("Registry must be models or workflows")
    return _doc(_safe_file(_root(root), f"config/registry/{name}.yaml"), f"config/registry/{name}.yaml")

load_qa = lambda *, root=None: _doc(_safe_file(_root(root), "config/qa.yaml"), "config/qa.yaml")
_env_path = lambda var: Path(os.environ[var]).expanduser() if os.environ.get(var) else None
projects_dir_override = lambda: _env_path("VSK_PROJECTS_DIR")
local_config_override = lambda: _env_path("VSK_LOCAL_CONFIG")

def _projects_override() -> Path | None:
    if (ov := projects_dir_override()) is not None and not ov.is_dir(): raise ConfigError("VSK_PROJECTS_DIR is not a directory")
    return ov

def project_source(name: str, *, root: Root = None) -> str:
    ov = _projects_override()
    return "overlay" if ov and _NAME.fullmatch(name) and (ov / f"{name}.yaml").is_file() else "repo"

def load_project(name: str, *, root: Root = None) -> dict[str, Any]:
    if not isinstance(name, str) or not _NAME.fullmatch(name): raise ConfigError("Invalid configuration name")
    if project_source(name, root=root) == "overlay":
        _no_links(p := projects_dir_override() / f"{name}.yaml", "overlay"); doc = _doc(p, p.name)
    else: doc = _doc(_safe_file(_root(root), f"config/projects/{name}.yaml"), f"config/projects/{name}.yaml")
    if doc.get("id") != name or not isinstance(doc.get("root_key"), str) or not isinstance(doc.get("paths"), dict) or not isinstance(doc.get("qa"), dict):
        raise ConfigError(f"Invalid project schema: {name}")
    return doc

def load_local(*, root: Root = None) -> dict[str, Any]:
    if (ov := local_config_override()) is not None:
        _no_links(ov, "overlay")
        if not ov.is_file(): raise ConfigError(f"Missing overlay file: {ov.name}")
        return _doc(ov, ov.name)
    return _doc(p, "config/local.yaml") if (p := _root(root) / "config/local.yaml").is_file() and (_no_links(p, "overlay") or True) else {}

def _encode(val: Any, enc: str) -> Any:
    if enc == "literal": return copy.deepcopy(val)
    if enc != "sigma_schedule" or not isinstance(val, dict) or type(val.get("count")) is not int or not 1 <= val["count"] <= 1000 or not isinstance(val.get("sigmas"), str):
        raise ConfigError("Invalid sigma step count or schedule")
    try: v = [float(x.strip()) for x in val["sigmas"].split(",")]
    except ValueError as exc: raise ConfigError("Sigma schedule contains non-numeric values") from exc
    if len(v) != val["count"] + 1 or not all(map(math.isfinite, v)) or v[0] != 1.0 or v[-1] != 0.0 or any(a < b or b < 0.0 for a, b in zip(v, v[1:])):
        raise ConfigError("Sigma schedule does not match the step count or monotonic bounds")
    return val["sigmas"]

def _apply(graph: dict[str, Any], params: Mapping[str, Any], values: Mapping[str, Any]) -> None:
    for key, val in values.items():
        if not isinstance(b := params.get(key), dict): raise ConfigError(f"Unknown recipe parameter: {key}")
        try: inputs = graph[b.get("node")]["inputs"]; cur = inputs[b.get("input")]
        except (KeyError, TypeError) as exc: raise ConfigError(f"Binding target absent: {key}") from exc
        if (enc := b.get("encoding", "literal")) not in _ENC: raise ConfigError(f"Unsupported encoding for {key}")
        if type(cur) is not type(rep := _encode(val, enc)): raise ConfigError(f"Input type mismatch: {key}")
        inputs[b["input"]] = rep

class RecipeSnapshot:
    def __init__(self, name: str, recipe: dict, graph: dict, recipe_sha: str, workflow_sha: str, workflow_path: str):
        self.name, self._recipe, self._graph = name, copy.deepcopy(recipe), copy.deepcopy(graph)
        self.recipe_sha256, self.workflow_sha256, self.workflow_path = recipe_sha, workflow_sha, workflow_path
    recipe = property(lambda self: copy.deepcopy(self._recipe))
    def materialize(self, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
        g = copy.deepcopy(self._graph); _apply(g, self._recipe["parameters"], self._recipe["defaults"])
        if overrides is not None and not isinstance(overrides, Mapping): raise ConfigError("Overrides must be a mapping")
        _apply(g, self._recipe["parameters"], overrides or {}); return g

def load_recipe_snapshot(name: str, *, root: Root = None) -> RecipeSnapshot:
    if not isinstance(name, str) or not _NAME.fullmatch(name): raise ConfigError("Invalid configuration name")
    base = _root(root)
    doc = _doc(raw := _safe_file(base, f"config/recipes/{name}.yaml").read_bytes(), f"config/recipes/{name}.yaml")
    params, defaults, wf = doc.get("parameters"), doc.get("defaults"), doc.get("workflow")
    if doc.get("id") != name or doc.get("kind") not in {"still", "video"} or not isinstance(params, dict) or not params or not isinstance(defaults, dict) or not isinstance(wf, dict) or not isinstance(wf.get("path"), str):
        raise ConfigError("Invalid recipe metadata or workflow declaration")
    if not isinstance(pin := wf.get("sha256"), str) or not _SHA.fullmatch(pin): raise ConfigError("Invalid workflow.sha256")
    if hashlib.sha256(wf_raw := _safe_file(base, wf["path"]).read_bytes()).hexdigest() != pin:
        raise ConfigError("Workflow SHA256 mismatch; update the recipe pin after review")
    try: graph = json.loads(wf_raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc: raise ConfigError("Workflow is not valid UTF-8 JSON") from exc
    if not isinstance(graph, dict) or not graph or not all(isinstance(n, dict) and isinstance(n.get("inputs"), dict) for n in graph.values()):
        raise ConfigError("Workflow must be a nonempty API node mapping with inputs")
    for field, spec in params.items():
        if not isinstance(field, str) or not isinstance(spec, dict) or spec.get("encoding", "literal") not in _ENC or spec.get("input") not in graph.get(spec.get("node"), {}).get("inputs", {}):
            raise ConfigError(f"Invalid binding or missing graph input: {field}")
    snap = RecipeSnapshot(name, doc, graph, hashlib.sha256(raw).hexdigest(), pin, wf["path"]); snap.materialize(); return snap

load_recipe = lambda name, *, root=None: load_recipe_snapshot(name, root=root).recipe
build_graph = lambda name, overrides=None, *, root=None: load_recipe_snapshot(name, root=root).materialize(overrides)
_stems = lambda folder: {p.stem for p in folder.glob("*.yaml") if _NAME.fullmatch(p.stem)} if folder else set()
list_recipes = lambda *, root=None: tuple(sorted(_stems(_root(root) / "config/recipes")))
list_projects = lambda *, root=None: tuple(sorted(_stems(_root(root) / "config/projects") | _stems(_projects_override())))

def resolve_path(key: str, *, root: Root = None, local: Mapping[str, Any] | None = None) -> Path | None:
    if not (val := os.environ.get("VSK_" + re.sub(r"[^A-Za-z0-9]+", "_", key).upper())):
        val = local if local is not None else load_local(root=root)
        for part in key.split("."): val = val.get(part) if isinstance(val, dict) else None
    return Path(val).expanduser() if isinstance(val, str) and val and not val.startswith("<") else None

def build_project(name: str, *, root: Root = None) -> dict[str, dict[str, Any]]:
    base, graphs = _root(root), {}
    if not isinstance(steps := load_project(name, root=base).get("steps"), list) or not steps:
        raise ConfigError(f"Project declares no steps: {name}")
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get("name"), str) or not isinstance(step.get("recipe"), str) or step["name"] in graphs:
            raise ConfigError(f"Invalid or duplicate step in project {name}")
        graphs[step["name"]] = build_graph(step["recipe"], step.get("overrides"), root=base)
    return graphs

def doctor(*, root: Root = None) -> dict[str, Any]:
    base = _root(root)
    recipes, projects = list_recipes(root=base), list_projects(root=base)
    pins = {n: load_recipe(n, root=base)["workflow"]["sha256"] for n in recipes}
    for p in projects: build_project(p, root=base)
    load_registry("models", root=base), load_qa(root=base)
    if "comfyui" not in _doc(_safe_file(base, "setup/pins.yaml"), "setup/pins.yaml") or "models" not in _doc(_safe_file(base, "setup/models.yaml"), "setup/models.yaml"):
        raise ConfigError("setup/pins.yaml or setup/models.yaml missing required keys")
    for k, e in load_registry("workflows", root=base).get("workflows", {}).items():
        if k in pins and (e or {}).get("sha256") != pins[k]: raise ConfigError(f"Registry pin for {k} differs from its recipe")
    ov, pdir = local_config_override(), projects_dir_override()
    if ov is not None: load_local(root=base)
    local = ({"source": "override (--local-config or VSK_LOCAL_CONFIG)", "path": str(ov)} if ov is not None
             else {"source": "repo config/local.yaml" if (base / "config/local.yaml").is_file() else "none"})
    return {"recipes": list(recipes), "projects": list(projects), "project_sources": {p: project_source(p, root=base) for p in projects},
            "projects_dir": {"source": "override (--projects-dir or VSK_PROJECTS_DIR)", "path": str(pdir)} if pdir is not None else {"source": "repo config/projects"},
            "local_config": local, "local_present": local["source"] != "none", "graph_sources_pinned": True, "network_calls": 0}
