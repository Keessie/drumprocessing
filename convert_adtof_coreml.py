#!/usr/bin/env python3
"""Convert an installed ADTOF-PyTorch model to Core ML.

This script deliberately imports the installed adtof_pytorch package and discovers
its public/model-loading surface rather than copying model architecture code.
It can list package/model metadata first, which makes failures explicit if the
upstream package API changes.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def package_report() -> dict[str, Any]:
    pkg = importlib.import_module("adtof_pytorch")
    report: dict[str, Any] = {
        "module_file": getattr(pkg, "__file__", None),
        "public_symbols": sorted(n for n in dir(pkg) if not n.startswith("_")),
    }
    for sub in ("model", "models", "inference", "transcribe", "cli"):
        try:
            mod = importlib.import_module(f"adtof_pytorch.{sub}")
        except Exception:
            continue
        report[sub] = {
            "module_file": getattr(mod, "__file__", None),
            "public_symbols": sorted(n for n in dir(mod) if not n.startswith("_")),
        }
    return report


def _call_zero_arg_factory(obj: Any) -> torch.nn.Module | None:
    if not callable(obj):
        return None
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    required = [
        p for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        and p.name != "self"
    ]
    if required:
        return None
    try:
        candidate = obj()
    except Exception:
        return None
    return candidate if isinstance(candidate, torch.nn.Module) else None


def load_adtof_model(weights: str | None = None) -> torch.nn.Module:
    """Load ADTOF-PyTorch using its actual public API."""
    pkg = importlib.import_module("adtof_pytorch")
    create_model = getattr(pkg, "create_frame_rnn_model", None)
    load_weights = getattr(pkg, "load_pytorch_weights", None)
    default_weights = getattr(pkg, "get_default_weights_path", None)
    calculate_n_bins = getattr(pkg, "calculate_n_bins", None)

    if not callable(create_model) or not callable(load_weights):
        raise RuntimeError(
            "Installed adtof_pytorch does not expose create_frame_rnn_model/load_pytorch_weights"
        )

    # The upstream CLI builds exactly this model then loads bundled weights.
    # Support small API variations by inspecting parameter names.
    kwargs = {}
    try:
        sig = inspect.signature(create_model)
        if "n_bins" in sig.parameters and callable(calculate_n_bins):
            kwargs["n_bins"] = calculate_n_bins()
    except Exception:
        pass

    try:
        model = create_model(**kwargs)
    except TypeError as first_error:
        # Current package normally has defaults; if not, provide its 5-class output size.
        try:
            model = create_model(n_classes=5, **kwargs)
        except Exception:
            raise RuntimeError(f"create_frame_rnn_model failed: {first_error}") from first_error

    weight_path = Path(weights) if weights else Path(default_weights()) if callable(default_weights) else None
    if weight_path is None:
        raise RuntimeError("Could not determine bundled ADTOF weight path")
    if not weight_path.is_file():
        raise FileNotFoundError(f"ADTOF weights not found: {weight_path}")

    # load_pytorch_weights may either mutate+return model or return a state dict.
    attempts = [
        lambda: load_weights(model, str(weight_path)),
        lambda: load_weights(model, weight_path),
        lambda: load_weights(str(weight_path), model),
        lambda: load_weights(weight_path, model),
        lambda: load_weights(str(weight_path)),
        lambda: load_weights(weight_path),
    ]
    errors = []
    loaded = None
    for attempt in attempts:
        try:
            loaded = attempt()
            break
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    else:
        raise RuntimeError("load_pytorch_weights failed:\n  " + "\n  ".join(errors))

    if isinstance(loaded, torch.nn.Module):
        model = loaded
    elif isinstance(loaded, dict):
        state = loaded.get("state_dict", loaded)
        model.load_state_dict(state)
    # None is valid for an in-place loader.
    model.cpu().eval()
    print(f"Weights: {weight_path}")
    return model


def choose_example_shape(model: torch.nn.Module, frames: int, bins: int) -> tuple[torch.Tensor, str]:
    """Probe ADTOF's actual feature layout.

    ADTOFFrameRNN permutes its input internally before Conv2d. The observed
    failure for [B,C,T,F] becoming Conv2d input [B,F,C,T] implies the public
    model input is channels-last: [B,T,F,C].
    """
    candidates = [
        (torch.zeros((1, frames, bins, 1), dtype=torch.float32), "B,T,F,C"),
        (torch.zeros((1, bins, frames, 1), dtype=torch.float32), "B,F,T,C"),
    ]
    errors = []
    with torch.no_grad():
        for x, layout in candidates:
            try:
                y = model(x)
                if isinstance(y, (tuple, list)):
                    y = y[0]
                if not torch.is_tensor(y):
                    raise TypeError(f"model returned {type(y).__name__}, not Tensor")
                if y.ndim != 3 or y.shape[-1] != 5:
                    raise ValueError(f"unexpected ADTOF output shape {tuple(y.shape)}")
                if y.shape[1] != frames:
                    raise ValueError(
                        f"input layout produced {y.shape[1]} output frames; expected {frames}"
                    )
                return x, layout
            except Exception as exc:
                errors.append(f"{layout} {tuple(x.shape)}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Could not determine model input layout. Probe errors:\n  " + "\n  ".join(errors))


def convert(args: argparse.Namespace) -> None:
    import coremltools as ct

    numpy_major = int(np.__version__.split(".")[0])
    if numpy_major >= 2:
        raise RuntimeError(
            f"NumPy {np.__version__} is incompatible with this TorchScript/Core ML conversion path. "
            "Create a clean conversion environment with numpy==1.26.4; see setup_coreml_env.sh."
        )

    model = load_adtof_model(args.weights)
    model.cpu().eval()
    example, layout = choose_example_shape(model, args.frames, args.bins)

    with torch.no_grad():
        torch_out = model(example)
        if isinstance(torch_out, (tuple, list)):
            torch_out = torch_out[0]
        torch_out = torch_out.detach().cpu().numpy()

    print(f"Model: {model.__class__.__module__}.{model.__class__.__name__}")
    print(f"Input layout: {layout}, shape={tuple(example.shape)}")
    print(f"PyTorch output shape: {torch_out.shape}")

    traced = torch.jit.trace(model, example, strict=False)
    traced = traced.eval()

    # ADTOF contains Python shape/control-flow expressions and manually unrolled
    # recurrent loops. A traced graph is therefore fixed to this frame count.
    # Use fixed 100-frame chunks on iOS rather than advertising a false dynamic shape.
    shape = tuple(example.shape)


    target = getattr(ct.target, args.target)
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="features", shape=shape, dtype=np.float32)],
        minimum_deployment_target=target,
        compute_precision=ct.precision.FLOAT16 if args.float16 else ct.precision.FLOAT32,
    )

    mlmodel.author = "ADTOF PyTorch / Core ML conversion"
    mlmodel.short_description = "Automatic drum transcription activations: kick, snare, toms, hi-hat, cymbals"
    mlmodel.user_defined_metadata["classes"] = "kick,snare,toms,hihat,cymbals"
    mlmodel.user_defined_metadata["midi_notes"] = "35,38,47,42,49"
    mlmodel.user_defined_metadata["thresholds"] = "0.22,0.24,0.32,0.22,0.30"
    mlmodel.user_defined_metadata["input_layout"] = layout
    mlmodel.user_defined_metadata["feature_bins"] = str(args.bins)
    mlmodel.user_defined_metadata["fps"] = "100"

    out = Path(args.output)
    if out.suffix != ".mlpackage":
        out = out.with_suffix(".mlpackage")
    mlmodel.save(str(out))
    print(f"Saved: {out}")

    # On macOS, compare Core ML and PyTorch numerically immediately.
    try:
        pred = mlmodel.predict({"features": example.numpy()})
        arrays = [np.asarray(v) for v in pred.values() if isinstance(v, (np.ndarray, list))]
        if arrays:
            coreml_out = arrays[0]
            if coreml_out.shape == torch_out.shape:
                diff = np.abs(coreml_out.astype(np.float32) - torch_out.astype(np.float32))
                print(f"Parity: MAE={diff.mean():.8f}, max_abs={diff.max():.8f}")
            else:
                print(f"Parity skipped: Core ML output shape {coreml_out.shape} != PyTorch {torch_out.shape}")
        else:
            print("Parity skipped: could not identify numeric Core ML output")
    except Exception as exc:
        print(f"Parity prediction skipped: {type(exc).__name__}: {exc}")


def main() -> int:
    p = argparse.ArgumentParser(description="Convert installed ADTOF-PyTorch weights/model to Core ML")
    p.add_argument("--output", default="ADTOF.mlpackage")
    p.add_argument("--weights", help="Optional checkpoint override; bundled ADTOF weights are used by default")
    p.add_argument("--frames", type=int, default=100, help="Representative trace length in 100-fps frames")
    p.add_argument("--min-frames", type=int, default=32)
    p.add_argument("--max-frames", type=int, default=6000)
    p.add_argument("--bins", type=int, default=84, help="ADTOF filterbank bins (84 in the released model)")
    p.add_argument("--target", default="iOS17", choices=["iOS15", "iOS16", "iOS17", "iOS18"])
    p.add_argument("--float16", action="store_true", help="Use FLOAT16 compute precision after FLOAT32 parity works")
    p.add_argument("--inspect", action="store_true", help="Print installed ADTOF package API and exit")
    args = p.parse_args()

    if args.inspect:
        print(json.dumps(package_report(), indent=2))
        return 0
    if args.min_frames > args.frames or args.frames > args.max_frames:
        p.error("Require min-frames <= frames <= max-frames")
    try:
        convert(args)
    except Exception as exc:
        print(f"error [{type(exc).__name__}]: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
