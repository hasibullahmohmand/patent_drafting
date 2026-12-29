"""Tests for Phase 3.5 contextual representation benchmark runner, checkpoint & resume."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from packages.evaluation.contextual_benchmark import (
    Phase35ExperimentConfig,
    estimate_phase35_workload,
    run_phase35_benchmark,
)
from packages.rag.search.bm25 import BM25Document, BM25SearchService
from packages.rag.search.semantic import PatentSearchResult


class TestPhase35Benchmark(unittest.TestCase):
    def _setup_mini_fixtures(self, root: Path) -> tuple[Path, Path]:
        p32 = root / "p32"
        p34 = root / "p34"
        (p32 / "patent_level").mkdir(parents=True)
        (p34 / "patent_level").mkdir(parents=True)
        (p32 / "patent_level" / "queries.json").write_text(
            json.dumps(
                {
                    "controlled_queries": [
                        {
                            "query_id": "PQ001",
                            "original_unsur_list": ["flanş", "pompa"],
                            "title": "Tahliye sistemi",
                            "exclude_patent_ids": [96],
                        }
                    ],
                    "end_to_end_ai_queries": [],
                }
            ),
            encoding="utf-8",
        )
        (p34 / "patent_level" / "qrels_v3.json").write_text(
            json.dumps(
                {
                    "judgments": [
                        {
                            "query_id": "PQ001",
                            "candidate_id": "PAT_10",
                            "relevance_grade": 3,
                            "judgment_source": "ai_assisted_contextual_assessment",
                            "human_review_status": "pending",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return p32, p34

    def test_exhaustive_requires_opt_in(self) -> None:
        with self.assertRaises(ValueError):
            Phase35ExperimentConfig(run_name="bad", stage="exhaustive", allow_exhaustive=False)

    def test_checkpoint_stop_and_resume_skips_completed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p32, p34 = self._setup_mini_fixtures(root)
            out_dir = root / "p35_run"

            cfg = Phase35ExperimentConfig(
                run_name="mini_p35",
                stage="semantic_representation_isolation",
                task="patent",
                models=("qwen3-embedding-0.6b-hf-fp16",),
                patent_query_formulations=("all_elements",),
                patent_candidate_representations=("all_elements", "title_all_elements"),
                phase32_dir=str(p32),
                phase34_dir=str(p34),
            )
            est = estimate_phase35_workload(cfg, output_dir=out_dir)
            self.assertEqual(est["total_experiments"], 2)
            self.assertEqual(est["estimated_embedding_queries_max"], 1)  # reused across 2 reps!

            mock_sem = MagicMock()
            mock_sem.embed_patent_query.return_value = ("Unsurlar: flanş, pompa", [0.1, 0.2], 0.01)
            mock_sem.retrieve_similar_patents.return_value = MagicMock(
                results=[
                    PatentSearchResult(1, 10, "P0010", "p10.xlsx", "t", ("flanş",), "col_g", "Unsurlar: flanş", 0.1, 0.9, 7, 28),
                    PatentSearchResult(2, 20, "P0020", "p20.xlsx", "t2", ("valf",), "col_g", "Unsurlar: valf", 0.2, 0.8, 7, 28),
                ]
            )

            # Stop after first experiment
            stop_counter = {"n": 0}
            def _stop_after_one() -> bool:
                stop_counter["n"] += 1
                return stop_counter["n"] > 2

            s1 = run_phase35_benchmark(
                cfg,
                output_dir=out_dir,
                authorized_remote=True,
                semantic_service=mock_sem,
                stop_check=_stop_after_one,
            )
            self.assertEqual(s1["status"], "stopped_partial")
            self.assertEqual(s1["completed_count"], 1)
            self.assertEqual(mock_sem.embed_patent_query.call_count, 1)

            # Resume finishes second experiment without re-embedding!
            s2 = run_phase35_benchmark(
                cfg,
                output_dir=out_dir,
                authorized_remote=True,
                semantic_service=mock_sem,
            )
            self.assertEqual(s2["status"], "completed")
            self.assertEqual(s2["completed_count"], 2)
            self.assertEqual(mock_sem.embed_patent_query.call_count, 1)  # reused vector cache!

            # qrels_v4 preserves qrels_v3 and marks new PAT_20 unjudged (None)
            q4 = json.loads((out_dir / "patent_level" / "qrels_v4.json").read_text(encoding="utf-8"))
            self.assertEqual(q4["preserved_v3_count"], 1)
            by_cid = {j["candidate_id"]: j for j in q4["judgments"]}
            self.assertEqual(by_cid["PAT_10"]["relevance_grade"], 3)
            self.assertIsNone(by_cid["PAT_20"]["relevance_grade"])
            self.assertEqual(by_cid["PAT_20"]["human_review_status"], "unjudged")

    def test_remote_authorization_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p32, p34 = self._setup_mini_fixtures(root)
            cfg = Phase35ExperimentConfig(
                run_name="unauth",
                stage="semantic_representation_isolation",
                task="patent",
                models=("qwen3-embedding-0.6b-hf-fp16",),
                phase32_dir=str(p32),
                phase34_dir=str(p34),
            )
            with self.assertRaises(PermissionError):
                run_phase35_benchmark(cfg, output_dir=root / "out", authorized_remote=False)


if __name__ == "__main__":
    unittest.main()
