import os
import json
import logging
import re
from typing import List, Dict
from tqdm import tqdm
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig
import sys
import threading

sys.path.append('/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe')
from shared import event_Func_Eval, event_Eval_Model, event_Eval_Func, event_Model_Eval, queue_Func_Eval, \
    queue_Eval_Model, queue_Eval_Func

LOG_FILE_PATH = '/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe/NSGA_Files/evaluation.log'


class DualLogger(object):
    def __init__(self, filename, stream):
        self.terminal = stream
        self.log = open(filename, 'a', encoding='utf-8', buffering=1)

    def write(self, message):
        try:
            self.terminal.write(message)
            self.terminal.flush()
            self.log.write(message)
            self.log.flush()
        except Exception:
            pass

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return getattr(self.terminal, 'isatty', lambda: False)()

os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)
sys.stdout = DualLogger(LOG_FILE_PATH, sys.stdout)
sys.stderr = DualLogger(LOG_FILE_PATH, sys.stderr)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class ShareGPTEvaluator:
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_model()
        self._validate_paths()

    def _load_model(self):
        logger.info("Loading Qwen3 model...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config["model_path"], trust_remote_code=True
        )

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config["model_path"],
            trust_remote_code=True,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype,
            device_map="auto",
            attn_implementation="sdpa"
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info("Qwen3 loaded.")

    def _validate_paths(self):
        for k in ["test_data_path", "output_dir"]:
            if not os.path.exists(self.config[k]):
                logger.error(f"Path not found: {self.config[k]}")
                raise FileNotFoundError(self.config[k])
    def _load_test_data(self) -> List[Dict]:
        logger.info(f"Loading test data from {self.config['test_data_path']}")
        with open(self.config["test_data_path"], "r", encoding="utf-8") as f:
            raw = json.load(f)

        cases = []
        for item in raw:
            instr = item.get("instruction", "").strip()
            inp = item.get("input", "").strip()
            ref = item.get("output", "").strip().upper()

            if not instr or not inp or ref not in ["A", "B", "C", "D"]:
                continue

            user_content = (
                f"{instr}\n\n{inp}\n\n"
                f"Please output only one letter: A, B, C, or D.\n"
                f"/no_think"
            )

            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Choose the correct option and answer strictly with A, B, C, or D."
                },
                {"role": "user", "content": user_content}
            ]

            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )

            cases.append({
                "context": prompt,
                "reference": ref,
                "raw_instruction": instr,
                "raw_input": inp
            })

        logger.info(f"Loaded {len(cases)} cases for evaluation")
        return cases

    def extract_answer(self, response_text: str) -> str:
        clean = response_text.strip().upper()
        if clean in ["A", "B", "C", "D"]:
            return clean
        match = re.search(r'\b([ABCD])\b', clean)
        if match:
            return match.group(1)
        for ch in clean:
            if ch in ["A", "B", "C", "D"]:
                return ch
        return "Unknown"

    def _generate_response(self, prompt):
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=16,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )

        gen_ids = [o[len(i):] for i, o in zip(inputs.input_ids, outputs)]
        return self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]

    def run_evaluation(self):
        cases = self._load_test_data()
        if not cases:
            logger.warning("No test cases available.")
            return

        correct = 0
        case_results = []

        for case in tqdm(cases, desc="Evaluating"):
            raw_response = self._generate_response(case["context"])
            prediction = self.extract_answer(raw_response)

            is_match = 1 if prediction == case["reference"] else 0
            correct += is_match

            case_results.append({
                "instruction": case["raw_instruction"],
                "input": case["raw_input"],
                "ground_truth": case["reference"],
                "raw_response": raw_response,
                "prediction": prediction,
                "is_correct": bool(is_match)
            })

        acc = round(correct / len(cases) * 100, 2)

        summary = {
            "accuracy": acc,
            "total_cases": len(cases)
        }

        self._save_summary(summary)
        self._save_cases(case_results)
        logger.info(f"Accuracy: {acc}%")

    def _save_summary(self, results: Dict):
        path = os.path.join(self.config["output_dir"], "evaluation_results.json")
        data = []
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    data = []
        data.append(results)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _save_cases(self, case_results: List[Dict]):
        path = os.path.join(self.config["output_dir"], "evaluation_cases.json")
        data = []
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    data = []
        data.extend(case_results)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

def process_eval():
    config = {
        "model_path": "/home/.temp/work/Qwen3-30B-A3B",
        "test_data_path": "/home/.temp/work/Normal_data/MMLU_clinical_knowledge_test.json",
        "output_dir": "/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe/NSGA_Files"
    }
    os.makedirs(config["output_dir"], exist_ok=True)

    evaluator = ShareGPTEvaluator(config)

    while True:
        print("Evaluation is pending ..\n")
        event_Func_Eval.wait()
        print("Evaluation begins\n")

        population_data = queue_Func_Eval.get()
        population_size = queue_Func_Eval.get()

        calculated = np.empty(population_size)

        for i in range(population_size):
            queue_Eval_Model.put(population_data[i])
            event_Eval_Model.set()
            event_Model_Eval.wait()

            evaluator.run_evaluation()

            event_Model_Eval.clear()

            json_path = '/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe/NSGA_Files/nums_experts.json'
            try:
                with open(json_path) as f:
                    num = json.load(f)
                calculated[i] = num["num_experts"] / num["total_num"]
            except Exception as e:
                logger.error(f"Error reading nums_experts.json: {e}")
                calculated[i] = 0.5

        queue_Eval_Func.put(calculated)
        event_Eval_Func.set()
        event_Func_Eval.clear()


def start_evaluation():
    t = threading.Thread(target=process_eval, daemon=True)
    t.start()