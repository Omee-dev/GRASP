class llama3_8b_baselines:
    ## Llama 3 and 3.1 ##

    # Direct verdict prompt
    vanilla = """
    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
    You are an expert in verifying the correctness of answers.
    <|eot_id|><|start_header_id|>user<|end_header_id>

    Given a question, an answer, and relevant information, determine if the answer correctly addresses the question based on the provided information.
    If the answer is correct, output "Correct." If the answer is incorrect, output "Incorrect."
    Only output one of these two values without any additional text.

    **Question:** {Question}
    **Answer:** {Answer}
    **Given Information:** {Context}

    **Output:**
    <|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    # Chain-of-THought reasoning
    cot = """
    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
    Assume you are an expert in verifying the facts.
    <|eot_id|><|start_header_id|>user<|end_header_id|>

    Given a question and an answer, verify if the provided answer accurately responds to the question based on available information. Let's think step by step.
    You have to output 'Correct' if the question is answered correctly with respect to the given Information; otherwise, output 'Incorrect'.
    Please note that Output can take only 2 possible values, either "Correct" or "Incorrect".
    Only generate the output, do not print any other text. 

    **Question:** {Question}
    **Answer:** {Answer}
    **Given Information:** {Context}

    **Output:**

    <|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    # Query Decomposition Strategy   
    query_decomposition = {
        "decompose": """
        <|begin_of_text|><|start_header_id|>system<|end_header_id|>
        You are an AI assistant designed to decompose complex questions into simple, stand-alone sub-questions.

        <|eot_id|><|start_header_id|>user<|end_header_id|>

        Given a multi-hop question, break it down into a list of minimal, independent sub-questions. Each sub-question should address only one aspect or step required to answer the original question, without relying on information from other sub-questions.

        **Question:** {given_question}

        **Output Format:** ["sub-question1", "sub-question2", "sub-question3", ...]

        <|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """,
        
        "answer": """
        <|begin_of_text|><|start_header_id|>system<|end_header_id|>
        You are a helpful AI assistant tasked with answering questions using provided information.
        <|eot_id|><|start_header_id|>user<|end_header_id|>

        For each question below, provide a concise and accurate answer based on the given information. Ensure each response directly addresses its corresponding question.

        **Questions:** {decomposed_question}
        **Given Information:** {given_information}

        **Output Format:** [{{"question": "sub-question1", "answer": "answer1"}}, {{"question": "sub-question2", "answer": "answer2"}}, ...]
        <|eot_id|><|start_header_id|>assistant<|end_header_id|>
            """,
        
        "verify": """
        <|begin_of_text|><|start_header_id|>system<|end_header_id|>
        You are an AI assistant trained to evaluate answers. Your task is to verify whether a provided answer to a main question is accurate based on answers to decomposed sub-questions. Your output should be strictly "Correct" if the answer is accurate, or "Incorrect" if it is not. Do not include any additional text.
        <|eot_id|><|start_header_id|>user<|end_header_id|>

        Given a main question, its answer, and supporting information from answers to decomposed sub-questions, determine if the main answer correctly addresses the question using this information. Note that these sub-questions were formed by breaking the main questions into smaller components.
        If the main answer aligns with the information, respond with "Correct"; otherwise, respond with "Incorrect."
        Output only one of these two values.

        **Main Question:** {given_question}
        **Main Answer:** {given_answer}
        **Supporting Information (from sub-questions):** {decomposed_question_answer}

        <|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    }

class qwen2_5_7b_baselines:

    # Direct verdict prompt
    vanilla = """
<|im_start|>system
You are an expert in verifying the correctness of answers.<|im_end|>
<|im_start|>user
Given a question, an answer, and relevant information, determine if the answer correctly addresses the question based on the provided information.

If the answer is correct, output "Correct." If the answer is incorrect, output "Incorrect."
Only output one of these two values without any additional text.

**Question:** {Question}
**Answer:** {Answer}
**Given Information:** {Context}

**Output:**<|im_end|>
<|im_start|>assistant
"""

    # Chain-of-thought reasoning
    cot = """
<|im_start|>system
Assume you are an expert in verifying the facts.<|im_end|>
<|im_start|>user
Given a question and an answer, verify if the provided answer accurately responds to the question based on available information. Let's think step by step.

You have to output "Correct" if the question is answered correctly with respect to the given information; otherwise, output "Incorrect".
Only generate the output, do not print any other text.

**Question:** {Question}
**Answer:** {Answer}
**Given Information:** {Context}

**Output:**<|im_end|>
<|im_start|>assistant
"""


    # Query Decomposition Strategy
    query_decomposition = {
        "decompose": """
<|im_start|>system
You are an AI assistant designed to decompose complex questions into simple, stand-alone sub-questions.<|im_end|>
<|im_start|>user
Given a multi-hop question, break it down into a list of minimal, independent sub-questions. Each sub-question should address only one aspect or step required to answer the original question, without relying on information from other sub-questions.

**Question:** {given_question}

**Output Format:** ["sub-question1", "sub-question2", "sub-question3", ...]<|im_end|>
<|im_start|>assistant
""",

        "answer": """
<|im_start|>system
You are a helpful AI assistant tasked with answering questions using provided information.<|im_end|>
<|im_start|>user
For each question below, provide a concise and accurate answer based on the given information. Ensure each response directly addresses its corresponding question.

**Questions:** {decomposed_question}
**Given Information:** {given_information}

**Output Format:** [{{"question": "sub-question1", "answer": "answer1"}}, {{"question": "sub-question2", "answer": "answer2"}}, ...]<|im_end|>
<|im_start|>assistant
""",

        "verify": """
<|im_start|>system
You are an AI assistant trained to evaluate answers.<|im_end|>
<|im_start|>user
Your task is to verify whether a provided answer to a main question is accurate based on answers to decomposed sub-questions.

Your output should be strictly "Correct" if the answer is accurate, or "Incorrect" if it is not. Do not include any additional text.

Given a main question, its answer, and supporting information from answers to decomposed sub-questions, determine if the main answer correctly addresses the question using this information.

**Main Question:** {given_question}
**Main Answer:** {given_answer}
**Supporting Information (from sub-questions):** {decomposed_question_answer}

**Output:**<|im_end|>
<|im_start|>assistant
"""
    }

class granite3_3_8b_baselines:
    
    vanilla = """
<|start_of_role|>system<|end_of_role|>
You are an expert in verifying the correctness of answers.
<|end_of_text|><|start_of_role|>user<|end_of_role|>

Given a question, an answer, and relevant information, determine if the answer correctly addresses the question based on the provided information.
If the answer is correct, output "Correct." If the answer is incorrect, output "Incorrect."
Only output one of these two values without any additional text.

Question: {Question}
Answer: {Answer}
Given Information: {Context}

Output:
<|end_of_text|><|start_of_role|>assistant<|end_of_role|>
"""

    cot = """
<|start_of_role|>system<|end_of_role|>
Assume you are an expert in verifying the facts.
<|end_of_text|><|start_of_role|>user<|end_of_role|>

Given a question and an answer, verify if the provided answer accurately responds to the question based on available information. Let's think step by step.
You have to output 'Correct' if the question is answered correctly with respect to the given Information; otherwise, output 'Incorrect'.
Please note that Output can take only 2 possible values, either "Correct" or "Incorrect".
Only generate the output, do not print any other text. 

Question: {Question}
Answer: {Answer}
Given Information: {Context}

Output:
<|end_of_text|><|start_of_role|>assistant<|end_of_role|>
"""

    query_decomposition = {
        "decompose": """
<|start_of_role|>system<|end_of_role|>
You are an AI assistant designed to decompose complex questions into simple, stand-alone sub-questions.
<|end_of_text|><|start_of_role|>user<|end_of_role|>

Given a multi-hop question, break it down into a list of minimal, independent sub-questions. Each sub-question should address only one aspect or step required to answer the original question, without relying on information from other sub-questions.

Question: {given_question}

Output Format: ["sub-question1", "sub-question2", "sub-question3", ...]
<|end_of_text|><|start_of_role|>assistant<|end_of_role|>
""",

        "answer": """
<|start_of_role|>system<|end_of_role|>
You are a helpful AI assistant tasked with answering questions using provided information.
<|end_of_text|><|start_of_role|>user<|end_of_role|>

For each question below, provide a concise and accurate answer based on the given information. Ensure each response directly addresses its corresponding question.

Questions: {decomposed_question}
Given Information: {given_information}

Output Format: [{{"question": "sub-question1", "answer": "answer1"}}, {{"question": "sub-question2", "answer": "answer2"}}, ...]
<|end_of_text|><|start_of_role|>assistant<|end_of_role|>
""",

        "verify": """
<|start_of_role|>system<|end_of_role|>
You are an AI assistant trained to evaluate answers. Your task is to verify whether a provided answer to a main question is accurate based on answers to decomposed sub-questions. Your output should be strictly "Correct" if the answer is accurate, or "Incorrect" if it is not. Do not include any additional text.
<|end_of_text|><|start_of_role|>user<|end_of_role|>

Given a main question, its answer, and supporting information from answers to decomposed sub-questions, determine if the main answer correctly addresses the question using this information. Note that these sub-questions were formed by breaking the main questions into smaller components.
If the main answer aligns with the information, respond with "Correct"; otherwise, respond with "Incorrect."
Output only one of these two values.

Main Question: {given_question}
Main Answer: {given_answer}
Supporting Information (from sub-questions): {decomposed_question_answer}
<|end_of_text|><|start_of_role|>assistant<|end_of_role|>
"""
    }


class llama4_maverick_baselines:

    vanilla = """
<|begin_of_text|><|header_start|>system<|header_end|>
You are an expert in verifying the correctness of answers.
<|eot|><|header_start|>user<|header_end|>

Given a question, an answer, and relevant information, determine if the answer correctly addresses the question based on the provided information.
If the answer is correct, output "Correct." If the answer is incorrect, output "Incorrect."
Only output one of these two values without any additional text.

Question: {Question}
Answer: {Answer}
Given Information: {Context}
If the answer is correct, output "Correct." If the answer is incorrect, output "Incorrect."
Only output one of these two values without any additional text.
Output:
<|eot|><|header_start|>assistant<|header_end|>"""

    cot = """
<|begin_of_text|><|header_start|>system<|header_end|>
Assume you are an expert in verifying the facts.
<|eot|><|header_start|>user<|header_end|>

Given a question and an answer, verify if the provided answer accurately responds to the question based on available information. Let's think step by step.
You have to output 'Correct' if the question is answered correctly with respect to the given Information; otherwise, output 'Incorrect'.
Please note that Output can take only 2 possible values, either "Correct" or "Incorrect".
Only generate the output, do not print any other text. 

Question: {Question}
Answer: {Answer}
Given Information: {Context}
You have to output 'Correct' if the question is answered correctly with respect to the given Information; otherwise, output 'Incorrect'.
Please note that Output can take only 2 possible values, either "Correct" or "Incorrect".
Only generate the output, do not print any other text. 
Output:

<|eot|><|header_start|>assistant<|header_end|>"""

    query_decomposition = {
    "decompose": """
<|begin_of_text|><|header_start|>system<|header_end|>
You are an AI assistant designed to decompose complex questions into simple, stand-alone sub-questions.
<|eot|><|header_start|>user<|header_end|>

Given a multi-hop question, break it down into a list of minimal, independent sub-questions. Each sub-question should address only one aspect or step required to answer the original question, without relying on information from other sub-questions.

Question: {given_question}

Output Format: ["sub-question1", "sub-question2", "sub-question3", ...]
<|eot|><|header_start|>assistant<|header_end|>
""",
    
    "answer": """
<|begin_of_text|><|header_start|>system<|header_end|>
You are a helpful AI assistant tasked with answering questions using provided information.
<|eot|><|header_start|>user<|header_end|>

For each question below, provide a concise and accurate answer based on the given information. Ensure each response directly addresses its corresponding question.

Questions: {decomposed_question}
Given Information: {given_information}

Output Format: [{{"question": "sub-question1", "answer": "answer1"}}, {{"question": "sub-question2", "answer": "answer2"}}, ...]
<|eot|><|header_start|>assistant<|header_end|>
""",
    
    "verify": """
<|begin_of_text|><|header_start|>system<|header_end|>
You are an AI assistant trained to evaluate answers. Your task is to verify whether a provided answer to a main question is accurate based on answers to decomposed sub-questions. Your output should be strictly "Correct" if the answer is accurate, or "Incorrect" if it is not. Do not include any additional text.
<|eot|><|header_start|>user<|header_end|>

Given a main question, its answer, and supporting information from answers to decomposed sub-questions, determine if the main answer correctly addresses the question using this information. Note that these sub-questions were formed by breaking the main questions into smaller components.
If the main answer aligns with the information, respond with "Correct"; otherwise, respond with "Incorrect."
Output only one of these two values.

Main Question: {given_question}
Main Answer: {given_answer}
Supporting Information (from sub-questions): {decomposed_question_answer}
Given a main question, its answer, and supporting information from answers to decomposed sub-questions, determine if the main answer correctly addresses the question using this information. Note that these sub-questions were formed by breaking the main questions into smaller components.
If the main answer aligns with the information, respond with "Correct"; otherwise, respond with "Incorrect."
Output only one of these two values.
<|eot|><|header_start|>assistant<|header_end|>
"""
}
