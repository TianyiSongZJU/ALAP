"""
This file support the template for QA tasks for SFT: alpaca_template, simple_qa_template
"""

QUESTION = 'question'
ANSWER = 'answer'

PROMPT = "prompt"
CHOSEN = "chosen"

#TODO 后续将支持模型原生 template

alpaca_template = """Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:{}\n ### Response: {}{}""" # % (instruction, response, eos_token)
alpaca_template_response = " ### Response:"

simple_qa_template = """### Question: {}\n ### Answer: {}{}""" # % (instruction, response, eos_token)
simple_qa_template_response = " ### Answer:"

TEMPLATE_DICT = {
    'alpaca': (alpaca_template, alpaca_template_response),
    'simple_qa': (simple_qa_template, simple_qa_template_response),
}

def get_formatting_prompts_func(template_name, eos_token):
    """
    Note: the key of the data should be named as 'question' and 'answer' after processing
    """
    overall_temp, response_temp = TEMPLATE_DICT[template_name]
    def formatting_prompts_func(example):    
        output_texts = []
        if isinstance(example[QUESTION], list) and isinstance(example[ANSWER], list):
            for i in range(len(example[QUESTION])):    
                text = overall_temp.format(example[QUESTION][i], example[ANSWER][i], eos_token)
                output_texts.append(text)
        elif isinstance(example[QUESTION], str) and isinstance(example[ANSWER], str):
            text = overall_temp.format(example[QUESTION], example[ANSWER], eos_token)    
            output_texts.append(text)
        else:
            raise ValueError("Unsupported data format: QUESTION and ANSWER must be both lists or both strings.")
        return output_texts
    return formatting_prompts_func, response_temp

def get_generation_prompts_func(template_name, mode='sft'):
    overall_temp, response_temp = TEMPLATE_DICT[template_name]
    if mode == "sft":
        def formatting_prompts_func(example):
            text = overall_temp.format(example[QUESTION], '', '')
            return text
        def get_question_func(example):
            return example[QUESTION]
        def get_answer_func(example):
            return example[ANSWER]
    elif mode == "dpo":
        def formatting_prompts_func(example):
            text = overall_temp.format(example[PROMPT], '', '')
            return text
        def get_question_func(example):
            return example[PROMPT]
        def get_answer_func(example):
            return example[CHOSEN]
    else:
        raise TypeError("Unsupport mode")
    return formatting_prompts_func, get_question_func, get_answer_func, response_temp
