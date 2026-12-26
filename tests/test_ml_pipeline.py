"""CPU-safe unit tests for MLX LoRA config/memory estimator, Ollama Modelfile export, and 56-task generator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ml import export_ollama, generate_train_tasks, train_lora


class TestMLPipelineCPUSafe(unittest.TestCase):
    def test_m3_pro_config_fits_within_18gb_budget_and_rejects_oversized(self) -> None:
        cfg = train_lora.load_config(train_lora.DEFAULT_CONFIG)
        mem = train_lora.estimate_peak_memory_gb(cfg)
        self.assertTrue(mem["fits_budget"], mem)
        self.assertLessEqual(mem["estimated_peak_gb"], 10.0)
        self.assertGreaterEqual(mem["headroom_gb"], 6.0)

        # Without gradient checkpointing + larger batch/seq, memory guard must reject.
        unsafe = {**cfg, "batch_size": 4, "max_seq_length": 4096, "grad_checkpoint": False}
        unsafe_mem = train_lora.estimate_peak_memory_gb(unsafe)
        self.assertFalse(unsafe_mem["fits_budget"])

    def test_train_lora_dry_run_splits_and_log_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sft = tmp_path / "sft.jsonl"
            rows = [
                {
                    "sample_id": f"s{i}",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": f"task {i}"},
                        {"role": "assistant", "content": '{"summary":"ok","changes":[]}'},
                    ],
                }
                for i in range(10)
            ]
            sft.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out_dir = tmp_path / "run"
            summary = train_lora.run_training(
                config_path=train_lora.DEFAULT_CONFIG,
                sft_jsonl=sft,
                output_dir=out_dir,
                dry_run=True,
            )
            self.assertEqual(summary["status"], "dry_run")
            self.assertEqual(summary["splits"]["total_samples"], 10)
            self.assertEqual(summary["splits"]["train_samples"] + summary["splits"]["valid_samples"], 10)
            self.assertTrue((out_dir / "resolved_mlx_config.yaml").is_file())
            self.assertTrue((out_dir / "training_run.json").is_file())

            log = (
                "Iter 10: Train loss 1.420, It/sec 1.2\n"
                "Iter 25: Val loss 1.180\n"
                "Iter 50: Train loss 0.890, It/sec 1.3\n"
                "Iter 50: Val loss 0.910\n"
            )
            parsed = train_lora.parse_mlx_log(log)
            self.assertEqual(parsed["final_train_loss"], 0.89)
            self.assertEqual(parsed["best_val"], {"iter": 50, "loss": 0.91})

    def test_export_ollama_dry_run_writes_modelfile_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            adapters = tmp_path / "adapters"
            adapters.mkdir()
            (adapters / "adapters.safetensors").write_bytes(b"mock-adapter-weights")
            (adapters / "adapter_config.json").write_text('{"rank": 8}', encoding="utf-8")
            card = tmp_path / "dataset_card.json"
            card.write_text(
                json.dumps({"leakage_audit": {"heldout_registry_sha256": "abc123"}}),
                encoding="utf-8",
            )

            out_fuse = tmp_path / "export_fuse"
            res_fuse = export_ollama.export_to_ollama(
                adapter_dir=adapters,
                output_dir=out_fuse,
                tag="local-engineer-coder:v1",
                mode="fuse-gguf",
                dataset_card_path=card,
                dry_run=True,
            )
            self.assertEqual(res_fuse["status"], "dry_run")
            self.assertEqual(res_fuse["heldout_registry_sha256"], "abc123")
            mf_text = (out_fuse / "Modelfile").read_text(encoding="utf-8")
            self.assertIn("PARAMETER temperature 0.0", mf_text)
            self.assertIn("PARAMETER seed 42", mf_text)
            self.assertIn("model-f16.gguf", mf_text)

            out_adapter = tmp_path / "export_adapter"
            res_adapter = export_ollama.export_to_ollama(
                adapter_dir=adapters,
                output_dir=out_adapter,
                tag="local-engineer-coder:v1-adapter",
                mode="adapter",
                ollama_base_tag="qwen2.5-coder:7b",
                dry_run=True,
            )
            self.assertEqual(res_adapter["mode"], "adapter")
            mf_ad = (out_adapter / "Modelfile").read_text(encoding="utf-8")
            self.assertIn("FROM qwen2.5-coder:7b", mf_ad)
            self.assertIn("ADAPTER ", mf_ad)

    def test_train_task_generator_has_50_plus_clean_self_verified_tasks(self) -> None:
        tasks = generate_train_tasks.generate_tasks()
        self.assertGreaterEqual(len(tasks), 50)
        names = [t["name"] for t in tasks]
        self.assertEqual(len(names), len(set(names)))
        audit = generate_train_tasks.validate_no_leakage(tasks)
        self.assertTrue(audit["clean"], audit["leaked"])

        # Spot-verify one task per category (and full 56-task check runs via CLI --verify).
        seen_cats: set[str] = set()
        for task in tasks:
            if task["category"] not in seen_cats:
                seen_cats.add(task["category"])
                ver = generate_train_tasks.self_verify_task(task)
                self.assertTrue(ver["ok"], ver)
        self.assertEqual(len(seen_cats), 4)


if __name__ == "__main__":
    unittest.main()
