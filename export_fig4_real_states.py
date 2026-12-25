#!/usr/bin/env python3
"""Export real StageMem-SNN internal states for Fig. 4.

This utility exports internal states from a trained StageMem checkpoint.
It reproduces one held-out CV fold using the project's own cv5.py pipeline, then
exports one real test trial's pre-neuron encoded current, ALIF spike sequence,
and post-reset membrane-state sequence.

The saved NPZ contains arrays in [hidden_channel, time] layout:
    encoded_seq  : output of encode_C -> encode_T -> BN, immediately before ALIF
    spike_seq    : ALIF spikes
    v_seq        : ALIF post-reset membrane states used by StageMem

It also saves stage-wise spike rates, membrane mean, the exact StageMem feature,
logits/probabilities, trial metadata, and (after retraining) a reusable checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train/load one StageMem-SNN CV fold and export real Fig.4 states."
    )
    p.add_argument(
        "--project_root", type=str, default=None,
        help="Directory containing cv5.py and tools/. Default: directory of this script."
    )
    p.add_argument("--dataset", choices=["bciiv2a", "bciiv2b"], default="bciiv2a")
    p.add_argument(
        "--data_dir", type=str, default=None,
        help="Processed EEG directory containing train/validate/test. If omitted, uses the project's default data/<dataset>/... path."
    )
    p.add_argument(
        "--subject", type=int, default=4,
        help="Subject ID. Default 4 for BCI-IV-2a; fold 4 is close to the reported overall mean."
    )
    p.add_argument("--fold", type=int, default=4, help="Held-out CV fold, 1..5. Default: 4.")
    p.add_argument("--seed", type=int, default=2025, help="CV/training seed. Default: 2025.")
    p.add_argument("--device", type=str, default="0", help="CUDA index, e.g. 0. Use cpu only with --alif_backend torch.")
    p.add_argument("--alif_backend", choices=["cupy", "torch"], default="cupy")

    p.add_argument(
        "--phase_k", type=int, default=None,
        help="Override stage count. Default: project final profile (2a=4, 2b=8)."
    )
    p.add_argument("--epoch", type=int, default=None, help="Override Stage-1 epochs. Default: final project profile.")
    p.add_argument("--stage2_epoch", type=int, default=None, help="Override Stage-2 epochs. Default: final project profile.")
    p.add_argument("--batch_size", type=int, default=None, help="Override training batch size.")

    p.add_argument(
        "--checkpoint_in", type=str, default=None,
        help="Optional checkpoint produced by this script or dynamics_feature_explanation.py --save_checkpoints. If omitted, the fold is retrained."
    )
    p.add_argument(
        "--checkpoint_out", type=str, default=None,
        help="Where to save the retrained checkpoint. Default: <output_stem>_checkpoint.pt."
    )

    p.add_argument(
        "--trial_select",
        choices=["median_correct", "first_correct", "highest_confidence", "index"],
        default="median_correct",
        help="How to select the held-out trial. median_correct avoids cherry-picking the easiest trial."
    )
    p.add_argument(
        "--trial_index", type=int, default=None,
        help="0-based index inside the held-out test fold; required when --trial_select index."
    )
    p.add_argument(
        "--class_id", type=int, default=None,
        help="Optional true-label filter (2a: 0=left,1=right,2=feet,3=tongue; 2b: 0=left,1=right)."
    )
    p.add_argument("--predict_batch_size", type=int, default=64)
    p.add_argument("--sampling_rate", type=float, default=250.0)
    p.add_argument("--output", type=str, default="fig4_trial_states.npz")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return str(value)


def main() -> None:
    cli = parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = Path(cli.project_root).expanduser().resolve() if cli.project_root else script_dir
    if not (project_root / "cv5.py").exists():
        raise FileNotFoundError(
            f"cv5.py was not found under {project_root}.\n"
            "Put this script in the StageMem-SNN project root, or pass "
            "--project_root /path/to/StageMem-SNN."
        )
    sys.path.insert(0, str(project_root))

    import numpy as np
    import torch
    from sklearn.model_selection import StratifiedKFold

    import cv5
    from tools.readout import _phase_bounds

    # Build the same argument namespace as the project's final CV5 pipeline.
    ns = cv5.build_arg_parser().parse_args([])
    ns.dataset = cli.dataset
    ns.model = "stagemem"
    ns.subjects = str(cli.subject)
    ns.seeds = str(cli.seed)
    ns.device = cli.device
    ns.data_dir = cli.data_dir
    ns.neuron = "alif"
    ns.readout = "phase_membrane"
    ns.alif_backend = cli.alif_backend
    ns.phase_k = cli.phase_k
    ns.epoch = cli.epoch
    ns.stage2_epoch = cli.stage2_epoch
    ns.batch_size = cli.batch_size
    ns.benchmark_warmup = 0
    ns.benchmark_repeats = 1
    ns.verbose = bool(cli.verbose)

    checkpoint = None
    if cli.checkpoint_in:
        checkpoint_path = Path(cli.checkpoint_in).expanduser().resolve()
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            for key in ("subject", "fold", "seed"):
                if key in checkpoint:
                    expected = {"subject": cli.subject, "fold": cli.fold, "seed": cli.seed}[key]
                    if int(checkpoint[key]) != int(expected):
                        raise ValueError(
                            f"Checkpoint {key}={checkpoint[key]} does not match CLI {key}={expected}."
                        )

        # Reuse model/training configuration embedded by project utilities.
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get("args"), dict):
            protected = {
                "dataset", "model", "subjects", "seeds", "device",
                "data_dir", "result_dir", "tag", "torch_device"
            }
            for key, value in checkpoint["args"].items():
                if hasattr(ns, key) and key not in protected:
                    setattr(ns, key, value)

            # Explicit Fig.4 CLI overrides still win.
            if cli.phase_k is not None:
                ns.phase_k = cli.phase_k
            if cli.epoch is not None:
                ns.epoch = cli.epoch
            if cli.stage2_epoch is not None:
                ns.stage2_epoch = cli.stage2_epoch
            if cli.batch_size is not None:
                ns.batch_size = cli.batch_size
            ns.alif_backend = cli.alif_backend

    cv5.finalize_args(ns)
    cv5.setup_device(ns)

    if not (1 <= cli.fold <= ns.n_splits):
        raise ValueError(f"--fold must be in 1..{ns.n_splits}, got {cli.fold}.")
    n_classes = cv5.dataset_num_classes(ns.dataset)
    if cli.class_id is not None and not (0 <= cli.class_id < n_classes):
        raise ValueError(f"--class_id must be 0..{n_classes - 1} for {ns.dataset}.")

    if cli.data_dir:
        data_dir = Path(cli.data_dir).expanduser().resolve()
    elif (
        isinstance(checkpoint, dict)
        and isinstance(checkpoint.get("args"), dict)
        and checkpoint["args"].get("data_dir")
    ):
        data_dir = Path(checkpoint["args"]["data_dir"]).expanduser().resolve()
    else:
        default_rel = cv5.default_processed_dir(ns.dataset, ns.model, ns.channels)
        data_dir = (project_root / default_rel).resolve()

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Processed data directory not found: {data_dir}\n"
            "The experiment-results archive itself does not contain the preprocessed EEG arrays. "
            "Point --data_dir to your local folder containing "
            "train/validate/test/data_id*.npy and label_id*.npy."
        )

    x, y = cv5.load_subject_arrays(data_dir, cli.subject)
    skf = StratifiedKFold(n_splits=ns.n_splits, shuffle=True, random_state=cli.seed)
    split = None
    for fold_no, (train_val_idx, test_idx) in enumerate(
        skf.split(np.zeros(len(y)), y), start=1
    ):
        if fold_no == cli.fold:
            split = (train_val_idx, test_idx)
            break
    if split is None:
        raise RuntimeError("Could not reconstruct the requested fold.")

    train_val_idx, test_idx = split
    train_idx, val_idx = cv5.split_train_val(
        train_val_idx,
        y,
        ns.val_ratio,
        cli.seed + cli.fold * 17 + cli.subject * 31,
    )

    x_train, y_train = x[train_idx].copy(), y[train_idx].copy()
    x_val, y_val = x[val_idx].copy(), y[val_idx].copy()
    x_test, y_test = x[test_idx].copy(), y[test_idx].copy()

    mean = std = None
    if ns.standardize:
        if (
            isinstance(checkpoint, dict)
            and checkpoint.get("mean") is not None
            and checkpoint.get("std") is not None
        ):
            mean = np.asarray(checkpoint["mean"], dtype=np.float32)
            std = np.asarray(checkpoint["std"], dtype=np.float32)
        else:
            mean, std = cv5.fit_standardizer(x_train)

        x_train = cv5.apply_standardizer(x_train, mean, std)
        x_val = cv5.apply_standardizer(x_val, mean, std)
        x_test = cv5.apply_standardizer(x_test, mean, std)

    if checkpoint is None:
        print(
            f"[Fig4 export] Retraining real final-config fold: dataset={ns.dataset}, "
            f"subject={cli.subject}, fold={cli.fold}, seed={cli.seed}, K={ns.phase_k}, "
            f"stage1={ns.epoch}, stage2={ns.stage2_epoch}."
        )
        result, detail, model = cv5._train_single(
            ns,
            x_train, y_train,
            x_val, y_val,
            x_test, y_test,
            n_classes,
            cli.subject,
            cli.seed,
            cli.fold,
            return_model=True,
        )
        print(f"[Fig4 export] Fold test accuracy = {result.accuracy * 100:.2f}%")
    else:
        n_channels, time_samples = cv5.infer_shape(x_train)
        model = cv5.build_model(ns, n_channels, n_classes, time_samples)
        state_dict = (
            checkpoint.get("state_dict", checkpoint)
            if isinstance(checkpoint, dict)
            else checkpoint
        )
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        result = None
        detail = None
        print(
            f"[Fig4 export] Loaded checkpoint: "
            f"{Path(cli.checkpoint_in).expanduser().resolve()}"
        )

    @torch.no_grad()
    def predict_all(arr: np.ndarray):
        model.eval()
        all_logits = []
        cv5.reset_spiking_state(model)
        bs = max(1, int(cli.predict_batch_size))
        for start in range(0, len(arr), bs):
            xb = torch.from_numpy(arr[start:start + bs]).to(
                ns.torch_device, dtype=torch.float32
            )
            logits = model(xb)
            all_logits.append(logits.detach().cpu())
            cv5.reset_spiking_state(model)

        logits = torch.cat(all_logits, 0)
        probs = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1)
        return logits.numpy(), probs.numpy(), pred.numpy()

    logits_all, probs_all, pred_all = predict_all(x_test)
    confidence_all = probs_all[np.arange(len(pred_all)), pred_all]

    if cli.trial_select == "index":
        if cli.trial_index is None:
            raise ValueError("--trial_index is required when --trial_select index.")
        if not (0 <= cli.trial_index < len(x_test)):
            raise IndexError(
                f"--trial_index must be 0..{len(x_test) - 1}, got {cli.trial_index}."
            )
        chosen = int(cli.trial_index)
    else:
        candidates = np.arange(len(x_test))
        if cli.class_id is not None:
            candidates = candidates[y_test[candidates] == cli.class_id]

        correct = candidates[pred_all[candidates] == y_test[candidates]]
        if len(correct) == 0:
            raise RuntimeError(
                "No correctly classified held-out trial matches the requested class/filter. "
                "Try another --class_id/fold, or use --trial_select index explicitly."
            )

        if cli.trial_select == "first_correct":
            chosen = int(correct[0])
        elif cli.trial_select == "highest_confidence":
            chosen = int(correct[np.argmax(confidence_all[correct])])
        elif cli.trial_select == "median_correct":
            conf = confidence_all[correct]
            target = float(np.median(conf))
            chosen = int(correct[np.argmin(np.abs(conf - target))])
        else:
            raise ValueError(f"Unknown trial selection: {cli.trial_select}")

    cv5.reset_spiking_state(model)
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(x_test[chosen:chosen + 1]).to(
            ns.torch_device, dtype=torch.float32
        )
        dyn = model.forward_dynamics(xb)
        probs_one = torch.softmax(dyn["logits"], dim=1)
    cv5.reset_spiking_state(model)

    # Model tensors are [T, B, C_h]. Fig.4 files use [C_h, T].
    encoded_seq = (
        dyn["input_current"][:, 0, :]
        .detach().cpu().numpy().T.astype(np.float32)
    )
    spike_seq = (
        dyn["spike_seq"][:, 0, :]
        .detach().cpu().numpy().T.astype(np.float32)
    )
    v_seq = (
        dyn["membrane_seq"][:, 0, :]
        .detach().cpu().numpy().T.astype(np.float32)
    )
    model_features = (
        dyn["features"][0].detach().cpu().numpy().astype(np.float32)
    )
    logits = dyn["logits"][0].detach().cpu().numpy().astype(np.float32)
    probabilities = (
        probs_one[0].detach().cpu().numpy().astype(np.float32)
    )

    if not (encoded_seq.shape == spike_seq.shape == v_seq.shape):
        raise RuntimeError(
            f"Unexpected state shapes: encoded={encoded_seq.shape}, "
            f"spike={spike_seq.shape}, v={v_seq.shape}"
        )

    hidden_channels, T = spike_seq.shape
    bounds = _phase_bounds(T, int(ns.phase_k))
    stage_bounds = np.asarray(bounds, dtype=np.int64)

    # This exactly reconstructs the canonical phase_membrane readout.
    stage_rates = np.stack(
        [spike_seq[:, lo:hi].mean(axis=1) for lo, hi in bounds],
        axis=0,
    ).astype(np.float32)  # [K, C_h]
    membrane_mean = v_seq.mean(axis=1).astype(np.float32)  # [C_h]
    stagemem_q = np.concatenate(
        [stage_rates.reshape(-1), membrane_mean], axis=0
    ).astype(np.float32)

    feature_max_abs_error = float(
        np.max(np.abs(stagemem_q - model_features))
    )
    if feature_max_abs_error > 1e-4:
        raise RuntimeError(
            "Exported StageMem reconstruction does not match model features; "
            f"max abs error={feature_max_abs_error:.3e}."
        )

    true_label = int(y_test[chosen])
    pred_label = int(np.argmax(probabilities))
    class_names = (
        ["Left hand", "Right hand", "Feet", "Tongue"]
        if ns.dataset == "bciiv2a"
        else ["Left hand", "Right hand"]
    )

    output = Path(cli.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = output.with_name(output.stem + "_meta.json")

    config_keys = [
        "dataset", "model", "channels", "n_splits", "val_ratio", "standardize",
        "lr", "optimizer", "epoch", "patience", "stage2_epoch", "stage2_lr",
        "stage2_stop_rule", "batch_size", "beta", "neuron", "alif_backend",
        "readout", "phase_k", "alif_init_rho", "alif_init_b", "alif_lr_ratio",
        "alif_warmup_epochs", "grad_clip", "spatial_enc", "csp_init",
        "temporal_enc",
    ]
    final_config = {
        k: _jsonable(getattr(ns, k))
        for k in config_keys
        if hasattr(ns, k)
    }

    metadata = {
        "source": "real held-out test trial from the project's StageMem-SNN pipeline",
        "synthetic": False,
        "dataset": ns.dataset,
        "subject": int(cli.subject),
        "fold": int(cli.fold),
        "seed": int(cli.seed),
        "test_fold_local_index": int(chosen),
        "pooled_subject_trial_index": int(test_idx[chosen]),
        "trial_selection": cli.trial_select,
        "requested_class_id": None if cli.class_id is None else int(cli.class_id),
        "true_label": true_label,
        "true_class_name": class_names[true_label],
        "predicted_label": pred_label,
        "predicted_class_name": class_names[pred_label],
        "confidence": float(probabilities[pred_label]),
        "correct": bool(pred_label == true_label),
        "sampling_rate_hz": float(cli.sampling_rate),
        "duration_s": float(T / cli.sampling_rate),
        "hidden_channels": int(hidden_channels),
        "time_steps": int(T),
        "phase_k": int(ns.phase_k),
        "stage_bounds_samples": stage_bounds.tolist(),
        "mean_firing_rate": float(spike_seq.mean()),
        "feature_reconstruction_max_abs_error": feature_max_abs_error,
        "array_layout": "[hidden_channel, time] for encoded_seq/spike_seq/v_seq",
        "encoded_seq_definition": (
            "encode_C -> encode_T -> BatchNorm output, "
            "immediately before the spiking neuron"
        ),
        "spike_seq_definition": "ALIF output spikes s_t",
        "v_seq_definition": (
            "post-reset ALIF membrane-state sequence returned by "
            "forward_dynamics and used by StageMem"
        ),
        "final_config": final_config,
        "checkpoint_loaded": (
            None
            if cli.checkpoint_in is None
            else str(Path(cli.checkpoint_in).expanduser().resolve())
        ),
    }

    np.savez_compressed(
        output,
        encoded_seq=encoded_seq,
        spike_seq=spike_seq,
        v_seq=v_seq,
        stage_rates=stage_rates,
        membrane_mean=membrane_mean,
        stagemem_q=stagemem_q,
        model_features=model_features,
        logits=logits,
        probabilities=probabilities,
        true_label=np.int64(true_label),
        pred_label=np.int64(pred_label),
        test_fold_local_index=np.int64(chosen),
        pooled_subject_trial_index=np.int64(test_idx[chosen]),
        subject=np.int64(cli.subject),
        fold=np.int64(cli.fold),
        seed=np.int64(cli.seed),
        phase_k=np.int64(ns.phase_k),
        sampling_rate_hz=np.float32(cli.sampling_rate),
        stage_bounds=stage_bounds,
        metadata_json=np.asarray(
            json.dumps(metadata, ensure_ascii=False)
        ),
    )
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if checkpoint is None:
        checkpoint_out = (
            Path(cli.checkpoint_out).expanduser().resolve()
            if cli.checkpoint_out
            else output.with_name(output.stem + "_checkpoint.pt")
        )
        cpu_state = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        }
        args_for_ckpt = {
            k: _jsonable(v)
            for k, v in vars(ns).items()
            if k != "torch_device" and not k.endswith("_list")
        }
        torch.save(
            {
                "state_dict": cpu_state,
                "mean": mean,
                "std": std,
                "subject": int(cli.subject),
                "fold": int(cli.fold),
                "seed": int(cli.seed),
                "args": args_for_ckpt,
                "test_accuracy": (
                    None if result is None else float(result.accuracy)
                ),
            },
            checkpoint_out,
        )
        print(f"[Fig4 export] Reusable checkpoint: {checkpoint_out}")

    print("\n[Fig4 export] REAL states exported successfully")
    print(f"  NPZ:          {output}")
    print(f"  Metadata:     {meta_path}")
    print(f"  encoded_seq:  {encoded_seq.shape}  (C_h x T)")
    print(
        f"  spike_seq:    {spike_seq.shape}  "
        f"mean firing rate={spike_seq.mean():.5f}"
    )
    print(f"  v_seq:        {v_seq.shape}")
    print(
        f"  Trial:        subject={cli.subject}, fold={cli.fold}, "
        f"local_test_index={chosen}, "
        f"true={true_label} ({class_names[true_label]}), "
        f"pred={pred_label} ({class_names[pred_label]}), "
        f"confidence={probabilities[pred_label]:.4f}"
    )
    print(
        "  StageMem check: max |reconstructed_q - model_features| = "
        f"{feature_max_abs_error:.3e}"
    )


if __name__ == "__main__":
    main()
