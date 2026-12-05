"""Registry of all depth models: short names, groups and lazy construction.

The registry only holds :class:`~blindspot.models.base.ModelInfo` and an import path, so listing models
needs no torch. :func:`create` imports the wrapper module when a model is actually used.
"""

import importlib
import os
from pathlib import Path

from blindspot.models.base import DepthModel, ModelInfo

_GITHUB_ZIPDEPTH = "extra: github (zipdepth @ git+https://github.com/fabiotosi92/ZipDepth)"

# name -> (info, "module:Class", constructor kwargs)
_SPECS: dict[str, tuple[ModelInfo, str, dict]] = {}


def _register(info: ModelInfo, target: str, **kwargs) -> None:
    _SPECS[info.name] = (info, target, kwargs)


# ---- Fine-tuning candidates (chosen in the final comparison, see docs/models.md) ----
_register(
    ModelInfo(
        "zipdepth",
        "ZipDepth Base",
        "ZipDepth",
        "relative",
        False,
        "github fabiotosi92/ZipDepth checkpoints/zipdepth_base.pth",
        install=_GITHUB_ZIPDEPTH,
        notes="input 384 px (short side), relative disparity",
    ),
    "blindspot.models.zipdepth:ZipDepth",
)
_register(
    ModelInfo(
        "unidepth2_s",
        "UniDepthV2 ViT-S",
        "UniDepth",
        "metric",
        True,
        "lpiccinelli/unidepth-v2-vits14",
        install="separate env, see docs/models.md",
        env="unidepth",
    ),
    "blindspot.models.unidepth:UniDepth2",
    model_id="lpiccinelli/unidepth-v2-vits14",
)
_register(
    ModelInfo(
        "m3d_s",
        "Metric3D v2 ViT-S",
        "Metric3D v2",
        "metric",
        True,
        "torch.hub yvanyin/metric3d metric3d_vit_small",
        install="extra: models (needs mmengine, no mmcv)",
        notes="input 616x1064, canonical focal 1000 px",
    ),
    "blindspot.models.metric3d:Metric3D",
    hub_model="metric3d_vit_small",
)

# ---- Accuracy reference and teacher (too large for the phone) ----
_register(
    ModelInfo(
        "da3m_l",
        "Depth Anything 3 Metric Large",
        "Depth Anything 3",
        "metric",
        True,
        "depth-anything/DA3METRIC-LARGE",
        install="separate env, see docs/models.md",
        env="da3",
        notes="metric depth = focal * output / 300",
    ),
    "blindspot.models.da3:DA3Metric",
    model_id="depth-anything/DA3METRIC-LARGE",
)

# ---- Baselines ----
_register(
    ModelInfo(
        "constant",
        "Constant 6 m",
        "Baseline",
        "metric",
        False,
        "none",
        install="none",
        notes="lower bound for every metric: the same depth everywhere, so it never alerts within 5 m",
    ),
    "blindspot.models.constant:ConstantDepth",
    depth_m=6.0,
)

CANDIDATES = ("zipdepth", "unidepth2_s", "m3d_s")
REFERENCE = ("da3m_l",)
BASELINES = ("constant",)

GROUPS: dict[str, tuple[str, ...]] = {
    # small models we fine-tune
    "candidates": CANDIDATES,
    # large model as an accuracy reference and teacher
    "reference": REFERENCE,
    "baseline": BASELINES,
    # use the focal length we pass in
    "camera": tuple(n for n, (i, _, _) in _SPECS.items() if i.uses_intrinsics),
    "metric": tuple(n for n, (i, _, _) in _SPECS.items() if i.kind == "metric"),
    "relative": tuple(n for n, (i, _, _) in _SPECS.items() if i.kind == "relative"),
    # runnable in the project environment (no separate env)
    "main": tuple(n for n, (i, _, _) in _SPECS.items() if i.env == "main"),
    "all": CANDIDATES + REFERENCE + BASELINES,
}


def names() -> list[str]:
    """All registered model names in registry order."""
    return list(_SPECS)


def info(name: str) -> ModelInfo:
    """Static info of a model.

    Raises:
        KeyError: If the name is unknown (the message lists the known names).
    """
    if name not in _SPECS:
        raise KeyError(f"Unknown model {name!r}. Known: {', '.join(_SPECS)}")
    return _SPECS[name][0]


def resolve(selection: str | list[str]) -> list[str]:
    """Expands group names and model names into a list of unique model names.

    Args:
        selection: Comma-separated string or list of model and group names, e.g. "candidates,da3m_l".

    Returns:
        Model names in the given order, without duplicates.

    Raises:
        KeyError: If an entry is neither a model nor a group.
    """
    items = selection.split(",") if isinstance(selection, str) else selection
    out: list[str] = []
    for item in (i.strip() for i in items):
        if not item:
            continue
        if item in GROUPS:
            out += GROUPS[item]
        elif item in _SPECS:
            out.append(item)
        else:
            raise KeyError(
                f"{item!r} is neither a model nor a group. Models: {', '.join(_SPECS)}; "
                f"groups: {', '.join(GROUPS)}"
            )
    return list(dict.fromkeys(out))


def create(name: str) -> DepthModel:
    """Instantiates a model wrapper (imports its module; does not load weights yet).

    Raises:
        KeyError: If the name is unknown.
        ImportError: If the wrapper's dependencies are missing.
    """
    model_info, target, kwargs = _SPECS[info(name).name]
    module_name, cls_name = target.split(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    return cls(model_info, **kwargs)


def register(model_info: ModelInfo, target: str, **kwargs) -> None:
    """Adds a model at run time (used by tests for dummy models).

    Args:
        model_info: Static info; its ``name`` must be new.
        target: Import path ``"module:Class"``; the class takes ``(info, **kwargs)``.
        **kwargs: Constructor arguments.

    Raises:
        ValueError: If the name is taken.
    """
    if model_info.name in _SPECS:
        raise ValueError(f"Model {model_info.name!r} is already registered")
    _register(model_info, target, **kwargs)


def register_checkpoint(name: str, path: Path) -> None:
    """Registers a fine-tuned ZipDepth checkpoint (see :mod:`blindspot.train.finetune`) as a metric model.

    Args:
        name: New short name, e.g. "zip_ft_01"; use a new name per training run, because predictions
            are cached by name.
        path: Checkpoint file written by ``fine_tune``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the name is taken.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    model_info = ModelInfo(
        name,
        f"{name} (fine-tuned ZipDepth)",
        "ZipDepth",
        "metric",
        False,
        str(path),
        install=_GITHUB_ZIPDEPTH,
        notes="fine-tuned checkpoint",
    )
    register(model_info, "blindspot.models.zipdepth:ZipDepth", checkpoint=str(path))


def unregister(name: str) -> None:
    """Removes a model added with :func:`register`."""
    _SPECS.pop(name, None)


def weights_dir() -> Path:
    """Directory for downloaded weights: ``$BLINDSPOT_WEIGHTS`` or ``~/.cache/blindspot/weights``."""
    path = Path(os.environ.get("BLINDSPOT_WEIGHTS", Path.home() / ".cache" / "blindspot" / "weights"))
    path.mkdir(parents=True, exist_ok=True)
    return path
