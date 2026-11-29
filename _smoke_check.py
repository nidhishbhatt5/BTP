import traceback
import sys
sys.path.insert(0, '.')

checks = [
    ('configs.default_config', 'from configs.default_config import HeteroDesignerConfig; HeteroDesignerConfig()'),
    ('models.semantic_encoder', 'from models.semantic_encoder import SemanticEncoder; from configs.default_config import HeteroDesignerConfig; SemanticEncoder(HeteroDesignerConfig())'),
    ('models.graph_encoder', 'from models.graph_encoder import GraphEncoder; from configs.default_config import HeteroDesignerConfig; GraphEncoder(HeteroDesignerConfig())'),
    ('models.node_predictor', 'from models.node_predictor import NodePredictor; from configs.default_config import HeteroDesignerConfig; NodePredictor(HeteroDesignerConfig())'),
    ('models.edge_predictor', 'from models.edge_predictor import EdgePredictor; from configs.default_config import HeteroDesignerConfig; EdgePredictor(HeteroDesignerConfig())'),
    ('models.hetero_designer', 'from models.hetero_designer import HeteroDesigner; from configs.default_config import HeteroDesignerConfig; HeteroDesigner(HeteroDesignerConfig())'),
    ('roles.roles', 'import roles.roles'),
    ('agents.base_llm', 'from agents.base_llm import create_mock_llm_pool; from configs.default_config import HeteroDesignerConfig; create_mock_llm_pool(HeteroDesignerConfig())'),
    ('agents.llm_pool', 'from agents.llm_pool import LLMPool; from configs.default_config import HeteroDesignerConfig; LLMPool.from_config(HeteroDesignerConfig(), use_mock=True)'),
    ('agents.executor', 'from agents.executor import MASExecutor; from agents.llm_pool import LLMPool; from configs.default_config import HeteroDesignerConfig; MASExecutor(LLMPool.from_config(HeteroDesignerConfig(), use_mock=True), HeteroDesignerConfig())'),
    ('data.gsm8k_loader', 'from data.gsm8k_loader import GSM8KLoader; from configs.default_config import HeteroDesignerConfig; GSM8KLoader(HeteroDesignerConfig())'),
    ('data.cold_start_generator', 'from data.cold_start_generator import ColdStartGenerator; from agents.llm_pool import LLMPool; from configs.default_config import HeteroDesignerConfig; ColdStartGenerator(HeteroDesignerConfig(), LLMPool.from_config(HeteroDesignerConfig(), use_mock=True))'),
    ('training.cold_start_trainer', 'from training.cold_start_trainer import ColdStartTrainer; from models.hetero_designer import HeteroDesigner; from configs.default_config import HeteroDesignerConfig; ColdStartTrainer(HeteroDesignerConfig(), HeteroDesigner(HeteroDesignerConfig()))'),
    ('training.rl_trainer', 'from training.rl_trainer import RLTrainer; from models.hetero_designer import HeteroDesigner; from agents.llm_pool import LLMPool; from configs.default_config import HeteroDesignerConfig; RLTrainer(HeteroDesignerConfig(), HeteroDesigner(HeteroDesignerConfig()), LLMPool.from_config(HeteroDesignerConfig(), use_mock=True))'),
    ('evaluation.evaluator', 'from evaluation.evaluator import Evaluator; from agents.llm_pool import LLMPool; from configs.default_config import HeteroDesignerConfig; Evaluator(HeteroDesignerConfig(), LLMPool.from_config(HeteroDesignerConfig(), use_mock=True))'),
]

for name, stmt in checks:
    print('===', name, '===')
    try:
        ns = {}
        exec(stmt, ns)
        print('OK')
    except Exception as e:
        print('FAIL', type(e).__name__, e)
        traceback.print_exc(limit=6)
