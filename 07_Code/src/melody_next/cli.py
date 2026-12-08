from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import platform
import time
from pathlib import Path

import torch

from .model import MelodyNextConfig, MelodyNextMT


def _local_receptive_fields(encoder) -> list[int]:
    field, jump = 1, 1
    fields = []
    operators = [encoder.stem, encoder.h0_block.depthwise,
                 encoder.pool1, encoder.h1_block.depthwise,
                 encoder.pool2, encoder.h2_block.depthwise,
                 encoder.pool3, encoder.region_block.depthwise]
    for index, operator in enumerate(operators):
        def scalar(value):
            return value[0] if isinstance(value, tuple) else value
        field += (scalar(operator.kernel_size) - 1) * scalar(getattr(operator, "dilation", 1)) * jump
        jump *= scalar(operator.stride)
        if index in (1, 3, 5, 7):
            fields.append(field)
    return fields


def run_check() -> dict:
    started = time.perf_counter()
    torch.manual_seed(20261021)
    config = MelodyNextConfig()
    dna = torch.eye(4).repeat(config.window_length // 4, 1).T.unsqueeze(0)
    positions = torch.tensor([[1, 501, 2001, 4001]], dtype=torch.long)
    query_mask = torch.ones_like(positions, dtype=torch.bool)
    track_ids = torch.arange(config.num_tracks).expand(positions.shape[1], -1)

    shapes = []
    parameter_count = 0
    mode_details = {}
    with torch.inference_mode():
        for mode in ("S", "A0", "A1"):
            model = MelodyNextMT(config, query_mode=mode).eval()
            trace = {}
            def see_query(_, args, kwargs):
                trace["attention_query_shape"] = list(kwargs["query"].shape)
            def see_ffn(_, args):
                trace["ffn_input_shape"] = list(args[0].shape)
            def see_encoder(_, args, output):
                trace["encoder_shapes"] = {name: list(getattr(output, name).shape)
                                           for name in ("h0", "h1", "h2", "region_memory")}
            handles = [model.decoder.cross_attention.register_forward_pre_hook(see_query, with_kwargs=True),
                       model.decoder.ffn.register_forward_pre_hook(see_ffn),
                       model.encoder.register_forward_hook(see_encoder)]
            logits = model(
                dna=dna,
                cpg_positions=positions,
                query_mask=query_mask,
                track_ids=track_ids,
            )
            for handle in handles:
                handle.remove()
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"{mode} produced non-finite logits")
            expected = (1, positions.shape[1], config.num_tracks)
            if tuple(logits.shape) != expected:
                raise RuntimeError(
                    f"{mode} returned {tuple(logits.shape)}, expected {expected}"
                )
            shapes.append(list(logits.shape))
            parameter_count = max(
                parameter_count,
                sum(parameter.numel() for parameter in model.parameters()),
            )
            mode_details[mode] = {
                **trace,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                "context_queries_per_window": trace["attention_query_shape"][1] * trace["attention_query_shape"][2],
                "ffn_track_axis": trace["ffn_input_shape"][2],
                "unused_e_proj_parameters": sum(p.numel() for p in model.decoder.e_proj.parameters()) if mode == "S" else 0,
            }

    try:
        package_version = version("melody-next")
    except PackageNotFoundError:
        package_version = "uninstalled-source"

    return {
        "format": "melody_next_scaffold_check_v1",
        "passed": True,
        "architecture_revision": "20261022_alignment_v1",
        "package_version": package_version,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
        "dtype": str(dna.dtype),
        "configuration": "e_ref_default",
        "d_model": config.d_model,
        "region_tokens": config.region_tokens,
        "region_layers": config.region_layers,
        "dna_shape": list(dna.shape),
        "query_shape": list(positions.shape),
        "model_output_shape": shapes[0],
        "query_modes_checked": ["S", "A0", "A1"],
        "largest_parameter_count": parameter_count,
        "mode_details": mode_details,
        "local_receptive_fields_bp": _local_receptive_fields(model.encoder),
        "distance_convention": "key_center_bp - query_center_bp",
        "performance_benchmark": False,
        "training_started": False,
        "optimizer_steps": 0,
        "real_sequence_or_label_reads": 0,
        "weight_reads": 0,
        "model_forward_calls": len(shapes),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Melody next-architecture checks")
    parser.add_argument(
        "--check",
        action="store_true",
        help="run synthetic CPU shape and contract checks",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        help="optionally write the check result as UTF-8 JSON",
    )
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("choose --check")

    result = run_check()
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

