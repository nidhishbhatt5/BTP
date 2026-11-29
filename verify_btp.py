import sys
sys.path.insert(0, '.')

# basic imports
from configs.default_config import HeteroDesignerConfig
from models.hetero_designer import HeteroDesigner
from agents.llm_pool import LLMPool
from agents.executor import MASExecutor
from data.gsm8k_loader import GSM8KLoader

cfg = HeteroDesignerConfig()
cfg.device = 'cpu'

# instantiate
model = HeteroDesigner(cfg)
pool = LLMPool.from_config(cfg, use_mock=True)
executor = MASExecutor(pool, cfg)
loader = GSM8KLoader(cfg)

# generate graph
query = 'What is 2 + 2?'
llm_descriptions = cfg.llm_descriptions
role_descriptions = __import__('roles.roles', fromlist=['get_role_descriptions']).get_role_descriptions()

graph = model.generate(query, llm_descriptions, role_descriptions, greedy=True)
print('GRAPH', graph)
print('NUM_AGENTS', graph.num_agents())

result = executor.execute(graph, query)
print('RESULT', result.extracted_answer)
rows = loader.get_train(max_samples=2)
print('TRAIN_SAMPLES', len(rows), rows[0]['numeric_answer'])
