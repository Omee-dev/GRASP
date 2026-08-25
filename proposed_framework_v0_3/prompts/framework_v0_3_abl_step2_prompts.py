# Contains zero shot prompts for the proposed method v0_3 for solving multi-hop qa over table+text for Llama 3.1 8B IT, Granite 3.3 8B IT, and Qwen 2.5 7B IT

STEP1_SYSTEM_PROMPT= """You are an assistant that extracts only concrete, verifiable facts from passages of text and produces a focused summary from a table to support answer verification."""
STEP1_USER_PROMPT= """
    We are verifying whether an answer is correct or incorrect with respect to a question, using the provided context that includes both a table and passages of text.

    Question: {Question}  
    Answer: {Answer}  
    Context: {Info}  

    When given a question, a proposed answer, and a context that includes both text and a table, your task is to:
    - Extract only the minimal and necessary atomic facts from the **text** portion that are required to determine if the answer is correct or incorrect.
    - Provide a **focused summary of the table**, including only the rows/columns or entries that help verify the answer.
    - Clearly separate extracted facts from the table summary.

    Always format your output in two sections:
    Textual Facts:
    - [fact 1]
    - [fact 2]

    Table Summary:
    - [summary 1]
    - [summary 2]
"""


STEP3_SYSTEM_PROMPT= """You are a reasoning assistant that creates modular, step-by-step plans to verify whether a proposed answer is supported by the provided context. Do not use external knowledge or assumptions.
"""
STEP3_USER_PROMPT= """
    We are verifying whether a proposed answer is correct or incorrect using the given context, which includes both passages of text and a table.

    Question: {Question}  
    Answer: {Answer}  
    Context: {Info}  

    Your task is to create a **step-by-step outline of a reasoning plan** that can be used to verify whether the answer is correct or incorrect based solely on the context.

    The plan should:
    - Explicitly state what should be checked or matched between the answer and the context.
    - Include references to relevant parts of the context (e.g., table values, entities, time references).
    - Avoid drawing conclusions — just describe the steps needed to reach one.
    - Be modular, so each step can later be evaluated or revised.

    Only output the reasoning steps, numbered in order.
"""

STEP4_SYSTEM_PROMPT= """You are a logical reasoning assistant that improves reasoning plans to verify whether a given answer is correct or incorrect with respect to a question, using a context that includes both a passage of text and a table."""
STEP4_USER_PROMPT= """
    Question: {Question}  
    Answer: {Answer}  

    Facts and Table Summary:  
    {facts}  

    Step-by-step ouline of a reasoning plan:  
    {reasoning_plan}  
    ---
    Revise the initial step-by-step outline of a reasoning plan using Facts and Table Summary:

    Based on the valid facts and table summary, revise the reasoning plan to:
    - Strengthen the steps that can now be supported
    - Ensure logical flow and support for verification

    Then, based on the improved reasoning plan, provide:

    "verification result": "Correct"  
    or  
    "verification result": "Incorrect" """

class llama3_1_8b_it:

    llama_prompt_template = \
    """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
    {system_prompt}
    <|eot_id|><|start_header_id|>user<|end_header_id|>
    {user_prompt}
    <|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

class granite3_3_8b_it:

    granite_prompt_template = \
    """<|start_of_role|>system<|end_of_role|>{system_prompt}<|end_of_text|>
    <|start_of_role|>user<|end_of_role|>{user_prompt}<|end_of_text|>
    <|start_of_role|>assistant<|end_of_role|>"""

class qwen2_5_7b_it:

    qwen_prompt_template = \
    """<|im_start|>system
    {system_prompt}<|im_end|>
    <|im_start|>user
    {user_prompt}<|im_end|>
    <|im_start|>assistant"""


