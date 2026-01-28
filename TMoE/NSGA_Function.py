import numpy as np
import logging
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize
from pymoo.core.callback import Callback
import json
import os
import sys
from transformers.models.qwen3_moe.modeling_qwen3_moe import start_processing

sys.path.append('/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe')

from MyEval_MMLU_NSGA import start_evaluation
from shared import event_Func_Eval, event_Eval_Model, event_Eval_Func, event_Model_Eval, queue_Func_Eval, queue_Eval_Model, queue_Eval_Func
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
start_processing()
start_evaluation()

class MyCallback(Callback):
    def __init__(self):
        super().__init__()

    def notify(self, algorithm):
        print(f"The {algorithm.n_gen} generation successfully obtained the result")
        f = algorithm.pop.get("F")
        print("The current objective function value F is:", f)

class SimpleProblem10(Problem):
    def __init__(self):
        n_var = 48
        n_obj = 2
        xl = np.ones(n_var, dtype=int) * 2
        xu = np.ones(n_var, dtype=int) * 8
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=0,
                         xl=xl, xu=xu, vtype=int)
        self._i = 0

    def _evaluate(self, x, out, *args, **kwargs):
        queue_Func_Eval.put(x)
        print("The x in this iteration:", x)
        queue_Func_Eval.put(x.shape[0])
        event_Func_Eval.set()
        event_Eval_Func.wait()

        with open('/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe/NSGA_Files/evaluation_results.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        print("Received accuracy evaluation data:", data)
        pop_size = x.shape[0]
        accuracy = np.empty(pop_size)
        calculated = np.empty(pop_size)
        j = 0
        while self._i < len(data):
            accuracy[j] = data[self._i]['accuracy']
            self._i += 1
            j += 1
        print("accuracy：", accuracy)
        calculated=queue_Eval_Func.get()
        print("calculated：", calculated)

        f1 = -accuracy
        f2 = calculated
        out["F"] = np.column_stack([f1, f2])
        event_Eval_Func.clear()

# Create problem instances
problem = SimpleProblem10()

# Reference direction (for DAS Dennis)
ref_dirs = get_reference_directions("das-dennis", problem.n_obj, n_partitions=10)

# Configuring NSGA2 with integer operators
algorithm = NSGA2(
    pop_size=len(ref_dirs),
    sampling=IntegerRandomSampling(),
    crossover=SBX(prob=1.0, eta=15, repair=RoundingRepair()),
    mutation=PM(eta=20, repair=RoundingRepair()),
    eliminate_duplicates=True
)

res = minimize(
    problem,
    algorithm,
    ('n_gen', 100),
    seed=1,
    callback=MyCallback(),
    save_history=True,
    verbose=True
)

print("Optimal decision variable (X):", res.X)
print("Objective function value (F):", res.F)

output_path = os.path.join(
    "/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen2_moe/NSGA_Files/great_x_key.json"
)
if os.path.exists(output_path):
    with open(output_path, 'r', encoding='utf-8') as f:
        try:
            data_save = json.load(f)
        except json.JSONDecodeError:
            data_save = []
else:
    data_save = []

data_save.append(res.X.tolist())
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(data_save, f, indent=2, ensure_ascii=False)
logging.info(f"The result has been saved to {output_path}")
