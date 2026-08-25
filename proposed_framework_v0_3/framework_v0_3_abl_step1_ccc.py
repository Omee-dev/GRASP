import csv
import csv
import json
import os
import logging
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Any
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM 
from utils.logging_config import setup_logging
from utils.filename_updater import FilenameUpdater
import prompts.proposed_framework_v0_3_prompts_mhqatt_zero_shot as prompts

# Setup seed for reproducibility
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

# ----------------------------- #
#    Argument Configuration     #
# ----------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(description="Run Proposed framework v0_2")

    parser.add_argument('-d', '--dataset_name', type=str, choices=["MHQATT-HYBRIDQA", "MHQATT-FINQA"], default=None, help="Choose MHQATT-HYBRIDQA or MHQATT-FINQA")
    parser.add_argument('-m', '--model_name', type=str, choices=["llama3_1_8b_it", "qwen2_5_7b_it", "granite3_3_8b_it"], default=None, help="Choose between llama3_1_8b_it, qwen2_5_7b_it and granite3_3_8b_it")
    parser.add_argument('-t', '--temperature', type=float, default=0.5, help="Set temperature value")
    parser.add_argument('-p', '--top_p', type=float, default=0.9, help="Set top p value for sampling.")
    parser.add_argument('--max_new_tokens', type=int, default=1024, help="Set max new tokens for generation")
    parser.add_argument('-s', '--seed', type=int, default=42, help="Set seed value for reproducibility")
    
    return parser.parse_args()

# load arguments
args = parse_args()

# Set seed
set_seed(args.seed)
logging.info(f"Seed set to {args.seed}")

# Set paths and model-dependent variables
args.project_root_path = Path.cwd().parent.parent.parent
args.data_path = args.project_root_path / f"datasets/{args.dataset_name}/{args.dataset_name.lower()}.csv"
args.output_path = args.project_root_path / f"predictions/{args.dataset_name.lower()}/proposed_framework_v0_3/"
args.log_file = f"./logs/{args.model_name}_{args.dataset_name}_0shot.log"

# Setup logging
setup_logging(logging_level="INFO", log_file=args.log_file)

# Output the arguments
logging.info(f"Log file stored as '{args.log_file}'")
logging.info(f"Model used: {args.model_name}")

# ----------------------------- #
#       Load Model & Tokenizer  #
# ----------------------------- #
model_and_tokenizer_dict = {
    'llama3_1_8b_it': "meta-llama/Llama-3.1-8B-Instruct",
    'qwen2_5_7b_it': "Qwen/Qwen2.5-7B-Instruct",
    'granite3_3_8b_it': "ibm-granite/granite-3.3-8b-instruct",
}
selected_model = model_and_tokenizer_dict[args.model_name]


tokenizer = AutoTokenizer.from_pretrained(selected_model)
model = AutoModelForCausalLM.from_pretrained(selected_model).to("cuda")
logging.info("Model and tokenizer loaded.")

tokenizer = AutoTokenizer.from_pretrained(selected_model)
model = AutoModelForCausalLM.from_pretrained(selected_model).to("cuda")
logging.info("Model and tokenizer loaded.")

STEP1 = model_prompt_template.replace("{system_prompt}", prompts.STEP1_SYSTEM_PROMPT).replace("{user_prompt}", prompts.STEP1_USER_PROMPT)
STEP2 = model_prompt_template.replace("{system_prompt}", prompts.STEP2_SYSTEM_PROMPT).replace("{user_prompt}", prompts.STEP2_USER_PROMPT)
STEP3 = model_prompt_template.replace("{system_prompt}", prompts.STEP3_SYSTEM_PROMPT).replace("{user_prompt}", prompts.STEP3_USER_PROMPT)
STEP4 = model_prompt_template.replace("{system_prompt}", prompts.STEP4_SYSTEM_PROMPT).replace("{user_prompt}", prompts.STEP4_USER_PROMPT)

def inference(prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p):
    """
    Helper function for inference
    ----------
    Parameters
    ----------
    prompt: string
    prompt for the generative model
    
    max_new_tokens: int
    Maximum number of token to be genearted 
    
    temperature: float
    temperature to parameterize the softmax
    ----------
    Returns the generated text
    """
    
    model_inputs = tokenizer([prompt], return_tensors="pt").to("cuda")

    # For removal of input string from the output string
    input_ids_cutoff = model_inputs.input_ids.size(dim=1)
    
    generated_ids = model.generate(**model_inputs,
                                   max_new_tokens=max_new_tokens,
                                   top_p = top_p,
                                   temperature = temperature,
                                   do_sample=True, 
                                   pad_token_id=tokenizer.eos_token_id)
    
    completion = tokenizer.decode(generated_ids[0][input_ids_cutoff:], skip_special_tokens=True)
    
    return completion


# Proposed framework
@dataclass
class ProposedFramework:
    """
    A class that executes a multi-step reasoning framework to verify
    the correctness of an answer with respect to a question and context.

    Attributes:
    -----------
    question : str
        The input question to verify.
    answer : str
        The proposed answer to verify.
    context : str
        The textual and tabular information used for verification.
    fact : str
        Pre-extracted fact (if available).
    llm : Callable
        A language model inference function. Defaults to `inference`.
    actions : list
        The ordered steps to execute.
    """
    question: str
    answer: str
    context: str
    llm: Callable = inference
    actions: List[str] = field(default_factory=lambda: ['step1', 'step2', 'step3', 'step4'])

    def __call__(self) -> List[str]:
        output = []

        for action in self.actions:
            if action == "step1":
                prompt = STEP1.format(
                    Question=self.question,
                    Answer=self.answer,
                    Info=self.context
                )
                self.step1_output = self.llm(prompt)
                output.append(self.step1_output)

            elif action == "step2":
                prompt = STEP2.format(
                    Question=self.question,
                    Answer=self.answer,
                    Info=self.context
                )
                self.step2_output = self.llm(prompt)
                output.append(self.step2_output)

            elif action == "step3":
                prompt = STEP3.format(
                    Question=self.question,
                    Answer=self.answer,
                    Info=self.context
                )
                self.step3_output = self.llm(prompt)
                output.append(self.step3_output)

            elif action == "step4":
                prompt = STEP4.format(
                    Question=self.question,
                    Answer=self.answer,
                    facts=self.step1_output.strip(),
                    uncertainties=self.step2_output.strip(),
                    reasoning_plan=self.step3_output
                )
                self.step4_output = self.llm(prompt)
                output.append(self.step4_output)

        return output

# New method run
# Data Fetching and Processing
logging.info(f"Reading data from {args.data_path}")

data = pd.read_csv(args.data_path)

# Convert dataframe column to list
if args.dataset_name == "MHQATT-HYBRIDQA":
    questions, answers, contexts, incorrect_answers = (
        data['questions'].tolist(),
        data['answers'].tolist(),
        data['contexts_table_text'].tolist(),
        data['incorrect_answers_cleaned'].tolist()
    )
elif args.dataset_name == "MHQATT-FINQA":
        questions, answers, contexts, incorrect_answers = (
        data['Questions'].tolist(),
        data['Answers'].tolist(),
        data['Contexts'].tolist(),
        data['incorrect_answers'].tolist()
    )

# Ensure path exists
pred_folder = os.path.join(args.output_path, args.model_name)
# To update the filename
filename_updater = FilenameUpdater(pred_folder=pred_folder)

# Output filename
output_filename = (
    f"{args.model_name}_proposed_framework_v0_3_"
    f"{args.dataset_name}_0shot_"
    f"S{args.seed}_T{str(args.temperature).replace('.','_')}_P{str(args.top_p).replace('.','_')}_.csv"
)
updated_output_filename = filename_updater.update(output_filename)

output_file = os.path.join(pred_folder, updated_output_filename)
logging.info(f"Saving to {output_file}")

if args.dataset_name == "MHQATT-HYBRIDQA": # If dataset is hybridqa sample
    with open(output_file, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["question", "answer", "context", "facts", "uncertainties", "reasoning plan", "updated plan"])  # header row

        # Run inference and write output
        logging.info('Inference started.')
        for i in tqdm(range(len(questions))):
            question, gt_answer, context, incorrect_answer = questions[i], answers[i], contexts[i], incorrect_answers[i]
            answer_to_use = gt_answer if i<300 else incorrect_answer

            step_fn = ProposedFramework(question=question, answer=answer_to_use, context=context)
            output = step_fn()
            logging.debug(f"OUTPUT TYPE: {type(output)}")
            logging.debug(f"OUTPUT LENGTH: {len(output)}")
            logging.debug(f"OUTPUT CONTENT: {output if isinstance(output, list) else 'NOT A LIST'}")


            writer.writerow([question, answer_to_use, context] + output)
            f.flush()
            logging.info(f'Iteration {i} finished.')
elif args.dataset_name == "MHQATT-FINQA": # If dataset is finqa sample
    with open(output_file, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["question", "answer", "context", "facts", "uncertainties", "reasoning plan", "updated plan"])  # header row

        # Run inference and write output
        logging.info('Inference started.')
        for i in tqdm(range(len(questions))):
            question, gt_answer, context, incorrect_answer = questions[i], answers[i], contexts[i], incorrect_answers[i]
            answer_to_use = gt_answer if i<443 else incorrect_answer

            step_fn = ProposedFramework(question=question, answer=answer_to_use, context=context)
            output = step_fn()
            logging.debug(f"OUTPUT TYPE: {type(output)}")
            logging.debug(f"OUTPUT LENGTH: {len(output)}")
            logging.debug(f"OUTPUT CONTENT: {output if isinstance(output, list) else 'NOT A LIST'}")


            writer.writerow([question, answer_to_use, context] + output)
            f.flush()
            logging.info(f'Iteration {i} finished.')
logging.info(f"\n✅ Finished inference. Saved to {output_file}")



