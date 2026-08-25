import csv
import json
import os
import logging
import random
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM 
from utils.logging_config import setup_logging
import prompts.baselines_mhqatt as prompts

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
    parser = argparse.ArgumentParser(description="Run MHQATT Baseline Inference")

    parser.add_argument('-d', '--dataset_name', type=str, choices=["MHQATT-HYBRIDQA", "MHQATT-FINQA"], default=None, help="Choose MHQATT-HYBRIDQA or MHQATT-FINQA")
    parser.add_argument('-m', '--model_name', type=str, choices=["llama3_1_8b_it", "qwen2_5_7b_it", "granite3_3_8b_it"], default=None, help="Choose between llama3_1_8b_it, qwen2_5_7b_it and granite3_3_8b_it")
    parser.add_argument('-t', '--temperature', type=float, default=0.6, help="Set temperature value")
    parser.add_argument('--max_new_tokens', type=int, default=1024, help="Set max new tokens for generation")
    parser.add_argument('-s', '--seed', type=int, default=42, help="Set seed value for reproducibility")
    
    return parser.parse_args()
# load arguments
args = parse_args()

# Set seed
set_seed(args.seed)

# Set paths and model-dependent variables
args.project_root_path = Path.cwd().parent.parent
args.data_path = args.project_root_path / f"datasets/{args.dataset_name}/{args.dataset_name.lower()}.csv"
args.output_path = args.project_root_path / f"predictions/baselines/{args.dataset_name.lower()}/"
args.log_file = f"./logs/{args.model_name}_{args.dataset_name}_baselines.log"

# Setup Logging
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

# ----------------------------- #
#       Inference               #
# ----------------------------- #
def inference(prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature):
    model_inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    input_ids_cutoff = model_inputs.input_ids.size(dim=1)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        top_p=1,
        temperature=temperature,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

    completion = tokenizer.decode(generated_ids[0][input_ids_cutoff:], skip_special_tokens=True)
    return completion

# ----------------------------- #
#      Query Decomposition      #
# ----------------------------- #
class query_decomposition_Wrapper:
    def __init__(self, question, answer, relevant_info) -> None:
        self.llm = inference
        self.actions = ["decompose", "answer", "verify"]
        self.given_question = question
        self.given_answer = answer
        self.given_relevant_para = relevant_info
        self.prompts = prompt_dict["query_decomposition"]

    def __call__(self):
        output = []
        for action in self.actions:
            if action == "decompose":
                prompt = self.prompts["decompose"].format(
                    given_question=self.given_question
                )
                self.decomposed_questions = self.llm(prompt)
                output.append(self.decomposed_questions)

            elif action == "answer":
                prompt = self.prompts["answer"].format(
                    decomposed_question=self.decomposed_questions,
                    given_information=self.given_relevant_para
                )
                self.decomposed_questions_answers = self.llm(prompt)
                output.append(self.decomposed_questions_answers)

            elif action == "verify":
                prompt = self.prompts["verify"].format(
                    given_question=self.given_question,
                    given_answer=self.given_answer,
                    decomposed_question_answer=self.decomposed_questions_answers
                )
                self.verification_output = self.llm(prompt)
                output.append(self.verification_output)

        return output


# ----------------------------- #
#    Utility to avoid overwrite #
# ----------------------------- #
def update_file_name(filename, pred_folder: Path):
    folder_content = list(pred_folder.glob("*.csv"))
    existing_names = [f.name for f in folder_content]
    base, ext = filename.rsplit(".", 1)
    run = 1
    while f"{base}{run}.{ext}" in existing_names:
        run += 1
    return f"{base}{run}.{ext}"

# ----------------------------- #
#         Main Experiment        #
# ----------------------------- #
model_prompts_dict = {"llama3_1_8b_it": getattr(prompts, 'llama3_8b_baselines'),
                 "granite3_3_8b_it": getattr(prompts, 'granite3_3_8b_baselines'),
                 "qwen2_5_7b_it": getattr(prompts, 'qwen2_5_7b_baselines')}
model_prompts = model_prompts_dict[f"{args.model_name}"]

logging.info(f"Prompts loaded for {args.model_name}")

prompt_dict = {
    "vanilla": model_prompts.vanilla,
    "cot_original": model_prompts.cot,
    "query_decomposition": model_prompts.query_decomposition,
}

# Setup model output directory
model_output_dir = args.output_path / args.model_name
model_output_dir.mkdir(parents=True, exist_ok=True)

# Load data
data = pd.read_csv(args.data_path)

logging.info(f"Data loaded.")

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

# Run for all prompt types
for prompt_type in prompt_dict.keys():
    # Create directory for each prompt type i.e. vanilla, cot original and query decomposition
    prompt_output_dir = model_output_dir / prompt_type
    prompt_output_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Inference started for Prompt type: {prompt_type}")
    logging.info(f"Saving to: {prompt_output_dir}")

    # Output file name
    file_name = f"{args.dataset_name}_{args.model_name}_{prompt_type}_.csv"
    file_name = update_file_name(file_name, prompt_output_dir)
    full_output_path = prompt_output_dir / file_name
    logging.info(f"Generated file name: {file_name}")


    # Main loop
    if args.dataset_name == "MHQATT-HYBRIDQA": # If dataset is hybridqa sample
        with open(full_output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(["Questions", "Contexts", "Answers", "generated_output"]) # write header

            # Run inference and write output
            for i in tqdm(range(len(questions)), desc=f"Inference - {prompt_type}"):
                question, answer, context, incorrect_answer = questions[i], answers[i], contexts[i], incorrect_answers[i]

                # Use correct answers for first 300, incorrect for rest
                answer_to_use = answer if i <= 300 else incorrect_answer
                if prompt_type == "query_decomposition":
                    query_decomposition_instance = query_decomposition_Wrapper(question, answer_to_use, context)
                    output = query_decomposition_instance()
                else:
                    current_prompt = prompt_dict[prompt_type].format(Question=question, Answer=answer_to_use, Context=context)
                    output = inference(current_prompt)

                writer.writerow([question, context, answer_to_use]+[output])
                logging.info(f"Iteration {i} finished.")

    elif args.dataset_name == "MHQATT-FINQA": # If dataset is finqa sample
        with open(full_output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(["Questions", "Contexts", "Answers", "generated_output"]) # write header

            # Run inference and write output
            for i in tqdm(range(len(questions)), desc=f"Inference - {prompt_type}"):
                question, answer, context, incorrect_answer = questions[i], answers[i], contexts[i], incorrect_answers[i]

                # Use correct answers for first 443, incorrect for rest
                answer_to_use = answer if i <= 443 else incorrect_answer
                if prompt_type == "query_decomposition":
                    query_decomposition_instance = query_decomposition_Wrapper(question, answer_to_use, context)
                    output = query_decomposition_instance()
                else:
                    current_prompt = prompt_dict[prompt_type].format(Question=question, Answer=answer_to_use, Context=context)
                    output = inference(current_prompt)

                writer.writerow([question, context, answer_to_use]+[output])
                logging.info(f"Iteration {i} finished.")


