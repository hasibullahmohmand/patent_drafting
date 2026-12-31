"""Unit tests for updating remote embedding/reranker endpoint URLs."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from apps.developer_workbench.services.registry_service import update_remote_endpoint_urls


class TestRegistryEndpointUpdate(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_emb = os.environ.get("EMBEDDING_API_BASE_URL")
        self._orig_rer = os.environ.get("RERANKER_API_BASE_URL")

    def tearDown(self) -> None:
        if self._orig_emb is None:
            os.environ.pop("EMBEDDING_API_BASE_URL", None)
        else:
            os.environ["EMBEDDING_API_BASE_URL"] = self._orig_emb
        if self._orig_rer is None:
            os.environ.pop("RERANKER_API_BASE_URL", None)
        else:
            os.environ["RERANKER_API_BASE_URL"] = self._orig_rer

    def test_in_session_update_does_not_modify_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            original = "EMBEDDING_API_BASE_URL=https://old-emb.trycloudflare.com\nOPENAI_API_KEY=sk-test-keep\n"
            env_path.write_text(original, encoding="utf-8")

            res = update_remote_endpoint_urls(
                embedding_url="https://new-emb.trycloudflare.com/",
                reranker_url="https://new-rer.trycloudflare.com/",
                persist_to_env=False,
                env_file=env_path,
            )
            self.assertFalse(res["persisted_to_env"])
            self.assertEqual(os.environ["EMBEDDING_API_BASE_URL"], "https://new-emb.trycloudflare.com")
            self.assertEqual(os.environ["RERANKER_API_BASE_URL"], "https://new-rer.trycloudflare.com")
            self.assertEqual(env_path.read_text(encoding="utf-8"), original)

    def test_invalid_url_raises_and_leaves_env_and_file_unchanged(self) -> None:
        os.environ["EMBEDDING_API_BASE_URL"] = "https://safe-emb.trycloudflare.com"
        os.environ["RERANKER_API_BASE_URL"] = "https://safe-rer.trycloudflare.com"
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            original = "EMBEDDING_API_BASE_URL=https://safe-emb.trycloudflare.com\n"
            env_path.write_text(original, encoding="utf-8")

            with self.assertRaises(ValueError):
                update_remote_endpoint_urls(
                    embedding_url="https://colab.research.google.com/drive/12345",
                    reranker_url="https://valid.trycloudflare.com",
                    persist_to_env=True,
                    env_file=env_path,
                )
            self.assertEqual(os.environ["EMBEDDING_API_BASE_URL"], "https://safe-emb.trycloudflare.com")
            self.assertEqual(os.environ["RERANKER_API_BASE_URL"], "https://safe-rer.trycloudflare.com")
            self.assertEqual(env_path.read_text(encoding="utf-8"), original)

            with self.assertRaises(ValueError):
                update_remote_endpoint_urls(
                    reranker_url="not-a-url",
                    persist_to_env=True,
                    env_file=env_path,
                )
            self.assertEqual(os.environ["RERANKER_API_BASE_URL"], "https://safe-rer.trycloudflare.com")

    def test_persist_to_env_updates_active_and_commented_keys_preserving_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "# Database\n"
                "DATABASE_URL=postgresql://u:p@127.0.0.1:5432/db\n"
                "EMBEDDING_API_BASE_URL=https://old-emb.trycloudflare.com\n"
                "# RERANKER_API_BASE_URL=\n"
                "OPENAI_API_KEY=sk-preserve-me\n",
                encoding="utf-8",
            )

            res = update_remote_endpoint_urls(
                embedding_url="https://new-emb.trycloudflare.com/",
                reranker_url="https://new-rer.trycloudflare.com/",
                persist_to_env=True,
                env_file=env_path,
            )
            self.assertTrue(res["persisted_to_env"])
            updated_text = env_path.read_text(encoding="utf-8")
            self.assertIn("# Database\n", updated_text)
            self.assertIn("DATABASE_URL=postgresql://u:p@127.0.0.1:5432/db\n", updated_text)
            self.assertIn("EMBEDDING_API_BASE_URL=https://new-emb.trycloudflare.com\n", updated_text)
            self.assertIn("RERANKER_API_BASE_URL=https://new-rer.trycloudflare.com\n", updated_text)
            self.assertIn("OPENAI_API_KEY=sk-preserve-me\n", updated_text)
            self.assertNotIn("old-emb.trycloudflare.com", updated_text)


if __name__ == "__main__":
    unittest.main()
