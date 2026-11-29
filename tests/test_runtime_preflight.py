import unittest
from unittest.mock import Mock, patch

from configs.default_config import HeteroDesignerConfig
from run_full_pipeline import make_pool


class RuntimePreflightTests(unittest.TestCase):
    def test_huggingface_pool_is_selected_without_cuda(self):
        config = HeteroDesignerConfig()
        config.device = "cpu"

        with patch(
            "run_full_pipeline.LLMPool.from_config",
            return_value=Mock(size=Mock(return_value=3)),
        ) as create_pool:
            pool = make_pool(config)

        self.assertIs(pool, create_pool.return_value)
        create_pool.assert_called_once_with(config, use_mock=False)

    def test_huggingface_pool_errors_are_not_replaced_with_mock_llms(self):
        config = HeteroDesignerConfig()
        with patch(
            "run_full_pipeline.LLMPool.from_config",
            side_effect=ImportError("transformers is missing"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Hugging Face LLM pool"):
                make_pool(config)


if __name__ == "__main__":
    unittest.main()
