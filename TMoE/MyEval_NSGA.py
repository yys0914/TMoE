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
from shared import event_Func_Eval, event_Eval_Model, event_Eval_Func, event_Model_Eval, queue_Func_Eval, queue_Eval_Model, queue_Eval_Func

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe/NSGA_Files/evaluation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ShareGPTEvaluator:
    def __init__(self, config: Dict):
        self.config = config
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
                raise FileNotFoundError(self.config[k])

    def _load_test_data(self):
        with open(self.config["test_data_path"], "r", encoding="utf-8") as f:
            raw = json.load(f)

        cases = []
        for item in raw:
            instr = item["instruction"].strip()
            inp = item["input"].strip()
            ref = item["output"].strip()

            user_content = f"{instr}\n\n{inp}\n\n/no_think"

            messages = [
                {"role": "system", "content": "You are a helpful assistant. Answer strictly with 0 or 1."},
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
                "reference": ref
            })

        return cases

    def extract_answer(self, text):
        text = text.strip()
        if text in ("0", "1"):
            return text
        m = re.search(r'\b([01])\b', text)
        if m:
            return m.group(1)
        for c in text:
            if c in ("0", "1"):
                return c
        return "Unknown"

    def _generate_response(self, prompt):
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=3,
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
        correct = 0
        results = []

        for case in tqdm(cases, desc="Evaluating"):
            raw = self._generate_response(case["context"])
            pred = self.extract_answer(raw)
            match = 1 if pred == case["reference"] else 0
            correct += match

            results.append({
                "reference": case["reference"],
                "raw": raw,
                "prediction": pred,
                "correct": bool(match)
            })

        acc = round(correct / len(cases) * 100, 2)

        self._save(acc, results)
        logger.info(f"Accuracy: {acc}%")

    def _save(self, acc, cases):
        out_dir = self.config["output_dir"]

        # summary
        sum_path = os.path.join(out_dir, "evaluation_results.json")
        if os.path.exists(sum_path):
            data = json.load(open(sum_path))
        else:
            data = []
        data.append({"accuracy": acc, "total": len(cases)})
        json.dump(data, open(sum_path, "w"), indent=2)

        # cases
        case_path = os.path.join(out_dir, "evaluation_cases.json")
        if os.path.exists(case_path):
            data2 = json.load(open(case_path))
        else:
            data2 = []
        data2.extend(cases)
        json.dump(data2, open(case_path, "w"), indent=2)


def process_eval():
    config = {
        "model_path": "/home/.temp/work/Qwen3-30B-A3B",
        "test_data_path": "/home/.temp/work/Normal_data/NSGA/SST-2_NSGA.json",
        "output_dir": "/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe/NSGA_Files"
    }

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

            with open(
                '/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe/NSGA_Files/nums_experts.json'
            ) as f:
                num = json.load(f)

            calculated[i] = num["num_experts"] / num["total_num"]

        queue_Eval_Func.put(calculated)
        event_Eval_Func.set()
        event_Func_Eval.clear()


def start_evaluation():
    t = threading.Thread(target=process_eval, daemon=True)
    t.start()
