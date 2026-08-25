import csv
import json
import os
import logging
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Any
import pandas as pd
from tqdm import tqdm
from ibm_watsonx_ai import APIClient
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.foundation_models.utils.enums import DecodingMethods
from utils.logging_config import setup_logging
from utils.env_loader import load_env
from utils.filename_updater import FilenameUpdater
import prompts.baselines_mhqatt_feverous as prompts

# Setup logging
setup_logging(logging_level="INFO", log_file='logs/granite_pf3.log')
# Load env variable
load_env()

# Setup credentials and client to access WatsonX
my_credentials = {
  "url": "https://us-south.ml.cloud.ibm.com",
  "apikey": os.environ["WATSONX_API_KEY"],
}

client = APIClient(my_credentials)

# ----------------------------- #
#    Argument Configuration     #
# ----------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(description="Run MHQATT Baseline Inference")

    parser.add_argument('-d', '--dataset_name', type=str, default="MHQATT-FEVEROUS", help="Use Feverous.")
    parser.add_argument('-m', '--model_name', type=str, choices=["llama3_1_8b_it", "granite3_3_8b_it"], default=None, help="Choose between llama3_1_8b_it, qwen2_5_7b_it and granite3_3_8b_it")
    parser.add_argument('-t', '--temperature', type=float, default=0.6, help="Set temperature value")
    parser.add_argument('--max_new_tokens', type=int, default=1024, help="Set max new tokens for generation")
    parser.add_argument('-s', '--seed', type=int, default=42, help="Set seed value for reproducibility")
    
    return parser.parse_args()
# load arguments
args = parse_args()

# Set Generation parameters (https://ibm.github.io/watsonx-ai-python-sdk/fm_model.html#metanames.GenTextParamsMetaNames)
generation_parameters = {
    GenParams.DECODING_METHOD: "sample",
    GenParams.MAX_NEW_TOKENS: args.max_new_tokens,
    # GenParams.TOP_P: args.top_p,
    GenParams.RANDOM_SEED: args.seed,
    GenParams.TEMPERATURE: args.temperature
}

# Set paths and model-dependent variables
args.project_root_path = Path.cwd().parent.parent
args.data_path = args.project_root_path / f"datasets/{args.dataset_name}/{args.dataset_name.lower()}.csv"
args.output_path = args.project_root_path / f"predictions/baselines/{args.dataset_name.lower()}/"
args.log_file = f"./logs/{args.model_name}_{args.dataset_name}_baselines.log"



# Output the arguments
logging.info(f"Log file stored as '{args.log_file}'")
logging.info(f"Model used: {args.model_name}")

# ----------------------------- #
#       Load Model & Tokenizer  #
# ----------------------------- #
if args.model_name == "llama3_1_8b_it":
    model_id = client.foundation_models.TextModels.LLAMA_3_2_11B_VISION_INSTRUCT
if args.model_name == 'granite3_3_8b_it':
    model_id = client.foundation_models.TextModels.GRANITE_3_3_8B_INSTRUCT # type: ignore
project_id = os.environ["WATSONX_PROJECT_ID"]
space_id = None
verify = False

#Initialize model parameters for inference
model = ModelInference(
  model_id=model_id,
  credentials=my_credentials,
  params=generation_parameters,
  project_id=project_id,
  space_id=space_id,
  verify=verify,
)

# Inference function to generate model predictions
def inference(prompt, generation_parameters):
    generated_response = model.generate(prompt=prompt, params=generation_parameters)
    output = generated_response["results"][0]["generated_text"]    # type: ignore
    return output
# ----------------------------- #
#      Query Decomposition      #
# ----------------------------- #
class query_decomposition_Wrapper:
    def __init__(self, claim, relevant_info, generation_parameters) -> None:
        self.llm = inference
        self.actions = ["decompose", "answer", "verify"]
        self.given_question = claim
        self.given_relevant_para = relevant_info
        self.prompts = prompt_dict["query_decomposition"]
        self.generation_parameters = generation_parameters  # Corrected assignment

    def __call__(self):
        output = []
        for action in self.actions:
            if action == "decompose":
                prompt = self.prompts["decompose"].format(
                    given_question=self.given_question
                )
                self.decomposed_questions = self.llm(prompt, self.generation_parameters)
                output.append(self.decomposed_questions)

            elif action == "answer":
                prompt = self.prompts["answer"].format(
                    decomposed_question=self.decomposed_questions,
                    given_information=self.given_relevant_para
                )
                self.decomposed_questions_answers = self.llm(prompt, self.generation_parameters)
                output.append(self.decomposed_questions_answers)

            elif action == "verify":
                prompt = self.prompts["verify"].format(
                    given_question=self.given_question,
                    given_answer=self.given_relevant_para,
                    decomposed_question_answer=self.decomposed_questions_answers
                )
                self.verification_output = self.llm(prompt, self.generation_parameters)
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
                }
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

# Convert dataframe column to list

claims, evidences, labels = (
    data['claim'].tolist(),
    data['evidence'].tolist(),
    data['label'].tolist())

# Run for all prompt types
# Run for all prompt types
for prompt_type in prompt_dict.keys():
    # Create directory for each prompt type
    prompt_output_dir = model_output_dir / prompt_type
    prompt_output_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Inference started for Prompt type: {prompt_type}")
    logging.info(f"Saving to: {prompt_output_dir}")

    # Output file name
    file_name = f"{args.dataset_name}_{args.model_name}_{prompt_type}_.csv"
    file_name = update_file_name(file_name, prompt_output_dir)
    full_output_path = prompt_output_dir / file_name
    logging.info(f"Generated file name: {file_name}")

    # Open output file for writing
    with open(full_output_path, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(["claim", "evidence", "label", "generated_output"])  # Write header

        # Run inference for each data row
        for i in tqdm(range(len(claims)), desc=f"Inference - {prompt_type}"):
            claim = claims[i]
            evidence = evidences[i]
            label = labels[i]

            try:
                if prompt_type == "query_decomposition":
                    query_decomposition_instance = query_decomposition_Wrapper(claim, evidence, generation_parameters)
                    output = query_decomposition_instance()
                else:
                    prompt_template = prompt_dict[prompt_type]
                    current_prompt = prompt_template.format(claim, evidence)
                    output = inference(current_prompt, generation_parameters=generation_parameters)

                writer.writerow([claim, evidence, label, output])
                logging.info(f"Iteration {i} finished.")
            except Exception as e:
                logging.error(f"Error during inference on index {i}: {e}")
                writer.writerow([claim, evidence, label, "ERROR"])

  