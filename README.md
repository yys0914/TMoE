
# Project Title

TMoE: A Hybrid Optimization Method Based on Expert Routing Pruning

---

## 1. Installation

### Environment Requirements
- Operating System: Linux
- Python Version: Python 3.11
- CUDA Version: CUDA 12.8

### Install Dependencies
```bash
pip install -r requirements.txt
````

---

## 2. Model Download

You can download the official model weight file provided by yourself.

---

## 3. File Structure

```text
TMoE/
├── modeling_qwen3_moe_Origin.py              # Original model file
├── modeling_qwen3_moe_Sub.py                 # The file used for threshold definition in local threshold clipping
├── modeling_qwen3_moe_NSGA.py                # Code for hierarchical k-value partitioning using the NSGA-II algorithm with local threshold pruning
├── modeling_qwen3_moe_Contra.py              # Comparative experiment on threshold descent
├── modeling_qwen3_moe_Only_NSGA.py           # Code using only the NSGA-II algorithm without the local threshold descent algorithm
├── modeling_qwen3_moe_OriginOut.py           # Code for testing the MoE time of the original model
├── modeling_qwen3_moe_SubOut.py              # MoE time code used for testing local threshold clipping
├── modeling_qwen3_moe_NSGAOut.py             # MoE time code used for testing local threshold clipping plus NSGA-II optimization
├── modeling_qwen3_moe_Look.py                # Code for viewing parameter transformations in MoE
├── MyEval.py                                 # Test and evaluation code for local relative threshold clipping values in the GLUE and GFD tasks
├── MyEval_MMLU.py                            # Test and evaluation code for local relative threshold clipping values in the MMLU task
├── MyEval_Contrast.py                        # Test and evaluation code for local fixed threshold clipping values in the GLUE and GFD tasks
├── MyEval_Contrast_MMLU.py                   # Test and evaluation code for local fixed threshold clipping values in the MMLU task
├── MyEval_NSGA.py                            # Test and evaluation code for using the NSGA-II algorithm to perform hierarchical k-value delimitation based on local relative thresholds in the GLUE and GFD tasks
├── MyEval_MMLU_NSGA.py                       # Test and evaluation code for using the NSGA-II algorithm to perform hierarchical k-value delimitation based on local relative thresholds in the MMLU task
├── MyEval_Only_NSGA.py                       # Test and evaluation code for hierarchical k-value delimitation using only the NSGA-II algorithm in GLUE and GFD tasks
├── MyEval_Only_NSGA_MMLU.py                  # Test and evaluation code for hierarchical k-value delimitation using only the NSGA-II algorithm in MMLU task
├── NSGA_Function.py                          # Functional file for optimization and iteration of the NSGA-II algorithm
├── shared.py                                 # Configuration file for thread synchronization and queued data transfer

```


---

## 4. Running the Code

### Basic Usage
```text
1.You need to download all the above files and place them in: /anaconda3/envs/your env name/lib/python3.11/site-packages/transformers/models/qwen3_moe.Other models follow the same path; qwen3-30B-A3B is used as an example here.
2.When performing non-NSGA-II experiments, the corresponding MyEval.py file is run; when performing NSGA-II experiments, the NSGA_Function.py file is run.
3.When you need to run the corresponding function, please change the model file name back to its original name: modeling_qwen3_moe.py.
4.Note that the paths to each file need to be replaced with paths specific to your own environment.
```
```bash
python MyEval.py
python NSGA_Function.py
```

