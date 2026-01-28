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

sys.path.append('/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe')
from transformers.models.qwen3_moe.modeling_qwen3_moe import start_processing
from shared import event_Eval_Model, event_Model_Eval, queue_Eval_Model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(
            '/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe/Only_NSGA/evaluation.log'),
        logging.StreamHandler()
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
        try:
            logger.info("Loading model and tokenizer...")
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

            # Multi-GPU support
            if torch.cuda.is_available() and torch.cuda.device_count() > 1:
                logger.info(f"Detected {torch.cuda.device_count()} GPUs, using device_map='auto'")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.config["model_path"],
                    trust_remote_code=True,
                    quantization_config=bnb_config,
                    device_map="auto",
                    torch_dtype=compute_dtype
                )
            else:
                logger.info("Using single GPU or CPU mode")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.config["model_path"],
                    trust_remote_code=True,
                    quantization_config=bnb_config,
                    torch_dtype=compute_dtype
                )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token or "[PAD]"
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Model loading failed: {e}")
            raise

    def _validate_paths(self):
        for key in ["test_data_path", "output_dir"]:
            if not os.path.exists(self.config[key]):
                raise FileNotFoundError(f"Path not found: {self.config[key]}")
        logger.info("All paths validated successfully")

    def _load_test_data(self) -> List[Dict]:
        logger.info(f"Loading test data from {self.config['test_data_path']}")
        with open(self.config["test_data_path"], 'r', encoding='utf-8') as f:
            raw = json.load(f)

        cases = []
        for idx, item in enumerate(raw):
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
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False
                )
            except TypeError:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )

            cases.append({
                "context": prompt_text,
                "reference": ref,
                "raw_input": inp,
                "raw_instruction": instr
            })

        logger.info(f"Loaded {len(cases)} cases for evaluation")
        return cases

    def extract_answer(self, response_text):
        clean_text = response_text.strip().upper()
        if clean_text in ["A", "B", "C", "D"]:
            return clean_text
        match = re.search(r'\b([ABCD])\b', clean_text)
        if match:
            return match.group(1)
        for char in clean_text:
            if char in ["A", "B", "C", "D"]:
                return char

        return "Unknown"

    def _generate_response(self, prompt: str) -> str:
        try:
            inputs = self.tokenizer(
                [prompt],
                return_tensors="pt"
            ).to(self.model.device)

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

            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, outputs)
            ]

            response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return response

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return ""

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
        logger.info(f"Summary results saved to {path}")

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
        logger.info(f"Case-level results saved to {path}")

    def run_evaluation(self):
        cases = self._load_test_data()
        if not cases:
            logger.warning("No test cases available.")
            return
        correct = 0
        case_results = []
        logger.info("Starting evaluation...")

        for case in tqdm(cases, desc="Evaluating cases"):
            raw_response = self._generate_response(case["context"])
            prediction = self.extract_answer(raw_response)
            is_match = 1 if prediction == case["reference"] else 0
            correct += is_match

            # Record each case result
            case_results.append({
                "instruction": case.get("raw_instruction", ""),
                "input": case.get("raw_input", ""),
                "ground_truth": case["reference"],
                "raw_response": raw_response,
                "prediction": prediction,
                "is_correct": bool(is_match)
            })

        accuracy = round(correct / len(cases) * 100, 2)
        summary = {
            "accuracy": accuracy,
            "total_cases": len(cases),
            "threshold": self.config.get("current_threshold", "N/A")
        }

        # Save both summary and case-level results
        self._save_summary(summary)
        self._save_cases(case_results)
        logger.info(f"Evaluation completed. Accuracy: {accuracy}%")


if __name__ == "__main__":
    start_processing()
    config = {
        "model_path": "/home/.temp/work/Qwen3-30B-A3B",
        "test_data_path": "/home/.temp/work/Normal_data/MMLU_clinical_knowledge_test.json",
        "output_dir": "/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe/Only_NSGA",
        "max_input_length": 2048,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20
    }

    evaluator = ShareGPTEvaluator(config)
    print("Beginning evaluation loop...\n")

    thresholds = np.arange(0.0, 0.1, 0.1)
    num_experts = np.empty(len(thresholds))
    total_num = np.empty(len(thresholds))
    i = 0

    for t in thresholds:
        print(f"--- Processing Threshold: {t:.2f} ---")
        evaluator.config["current_threshold"] = t
        queue_Eval_Model.put(t)
        event_Eval_Model.set()
        event_Model_Eval.wait()
        evaluator.run_evaluation()
        event_Model_Eval.clear()
        thresh_data_path = '/home/.temp/anaconda3/envs/yys/lib/python3.11/site-packages/transformers/models/qwen3_moe/Only_NSGA/threshold_data.json'
        with open(thresh_data_path, 'r', encoding='utf-8') as file1:
            num = json.load(file1)
        num_experts[i] = num['num_experts']
        total_num[i] = num['total_num']
        i = i + 1

    print("Evaluation loop complete.")
    with np.errstate(divide='ignore', invalid='ignore'):
        result = num_experts / total_num

    print("The retention rate of experts is:", result)

    logger.info("=" * 20 + " Final Statistical Summary " + "=" * 20)
    logger.info(f"Final Expert Retention Rates (All Thresholds): {result.tolist()}")

    file_path = os.path.join(config["output_dir"], "evaluation_results.json")
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)

        if len(data) > 0:
            base_acc = data[0]['accuracy']
            logger.info(f"Baseline Accuracy (Threshold {thresholds[0]:.2f}): {base_acc}%")
            print(f"Baseline Accuracy (Threshold {thresholds[0]:.2f}): {base_acc}")

            for j in range(len(thresholds)):
                if j < len(data):
                    current_acc = data[j]['accuracy']
                    diff = current_acc - base_acc

                    current_retention = result[j] if j < len(result) else 0.0

                    log_msg = (
                        f"[Threshold {thresholds[j]:.2f}] "
                        f"Retention: {current_retention:.4f} ({current_retention * 100:.1f}%) | "
                        f"Accuracy: {current_acc}% | "
                        f"Gain vs Base: {diff:+.2f}%"
                    )

                    logger.info(log_msg)
                    if j > 0:
                        print(f"threshold {thresholds[j]:.2f} ,accuracy revenue: {diff:.2f}")

    logger.info("=" * 20 + " End of Evaluation " + "=" * 20)