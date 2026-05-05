import json, os
import argparse
from util import outputFilter, format_docs
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from typing import Iterable, Dict
import gzip


def write_jsonl(filename: str, data: Iterable[Dict], append: bool = False):
    """
    Writes an iterable of dictionaries to jsonl
    """
    if append:
        mode = 'ab'
    else:
        mode = 'wb'
    filename = os.path.expanduser(filename)
    if filename.endswith(".gz"):
        with open(filename, mode) as fp:
            with gzip.GzipFile(fileobj=fp, mode='wb') as gzfp:
                for x in data:
                    gzfp.write((json.dumps(x) + "\n").encode('utf-8'))
    else:
        with open(filename, mode) as fp:
            for x in data:
                fp.write((json.dumps(x) + "\n").encode('utf-8'))

def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument('--model', type=str, required=True, choices=['gpt4o_mini', 'QWen7B', 'QWen32B', 'DPS_coder', 'R1_QWen32B'])
    parser.add_argument('--opr', type=str, required=False, choices=['insertParamName', 'newParamName', 'noExample', 'noParam', 'noDescription', 'addPrefix', 'synonyms', 'onlyExample', 'codeSynonyms', 'codePrefix'])
    parser.add_argument('--r', type=str, required=True, choices=['BM25', 'top1'])
    parser.add_argument('--p', type=str, required=True, choices=['pandas', 'ibis', 'geopandas', 'ivy', 'polars', 'diffExampleIvy'])
    parser.add_argument('--RAG', type=str, required=True, choices=['no', 'correct', 'correctParam', 'dirty', 'dirtyParam'])
    
    args = parser.parse_args()
    print(f"{args}\n****************\n")

    if args.RAG.endswith('Param') and args.p != 'pandas' and args.p != 'diffExampleIvy':
        task_path = f'{args.p}Tasks_moreParams.jsonl'
    else:
        task_path = f'{args.p}Tasks.jsonl'
    with open(task_path, 'r') as f:
        tasks = json.load(f)
        f.close()

    ## RAG
    # rag path
    if args.r == 'BM25':
        args.r = 'byPBEQuery_' + args.r
    if args.RAG == 'no':
        rag_path = None
    else:
        rag_path = f"{args.p}RetrivalResults_{args.r}_{len(tasks)}"
        if args.opr is not None:# and args.opr != 'addPrefix' and args.opr != 'synonyms':
            assert(args.RAG == 'dirty' or args.RAG == 'dirtyParam')
            rag_path += '_' + str(args.opr)
        rag_path += '.jsonl'
    
    # compute retrival acc
    retrieved_docs = []
    if args.RAG != 'no':
        with open(rag_path, 'r') as f:
            retrieved_docs = f.readlines()
            retrieved_docs = [json.loads(x) for x in retrieved_docs]
            f.close()
        acc = []
        for item in retrieved_docs:
            doc_list = [x['doc_id'] for x in item['contents']]
            if item['task_id'] in doc_list:
                acc.append(item['task_id'])
        print(f"correcly retrieved: {len(acc)}")

    ## model
    model_dict = {'gpt4o_mini': 'gpt-4o-mini', 
                  'QWen32B': 'Qwen/Qwen2.5-Coder-32B-Instruct', 
                  'QWen7B': 'Qwen/Qwen2.5-Coder-7B-Instruct', 
                  'DPS_coder': 'deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct',
                  'R1_QWen32B': 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B'}
    model = None
    if args.model.startswith('gpt'):
        os.environ['OPENAI_API_KEY'] = "your key"
        model = AzureChatOpenAI(
            azure_endpoint= "your endpoint",
            azure_deployment=model_dict[args.model],
            openai_api_version='2024-06-01',
            temperature=0,
        )
        print(f"model: {model.deployment_name}")
    else:
        openai_api_key = "EMPTY"  
        openai_api_base = "http://localhost:8000/v1" 
        model = ChatOpenAI(
            openai_api_key=openai_api_key,
            openai_api_base=openai_api_base,
            model=model_dict[args.model], 
            temperature=0, 
        )
        print(f"model: {model.model_name}")

    ## prompt template
    ragDocs = 'Before the problem, I will give you some documents of APIs to help you finish the task. But not all of these documents are useful. You should refer to those that are relevant to the problem and ignore those useless. And you must faithfully follow the documents that you find useful.'
    onlyCode2Complete = 'You can only respond a code to complete. DO NOT respond any code context.'

    system_template = f"""As an expert in Python programming, you can solve a code completion problem using APIs. 
    {'' if args.RAG == 'no' else ragDocs}
    I will give a code snippet where one of the lines is <code to complete> and an expected output of this code.
    You should infer code intent based on code context and output. Then complete it using an API and print the result.
    You must not change the context, just fill in <code to complete>.
    {onlyCode2Complete}
    You must use 'print(<your result>)' to show the result at the end of your code.
    You must respond in a markdown code block. You can only respond one block of Python script."""
    rag_template = """There are API documents:
    ```
    {docs}
    ```
    Please complete the following problem by referring to the relevant documents above.
    # Code Context:
    ```
    {context}
    ```
    # Expected Output:
    ```
    {output}
    ```
    Complete it using an API.
    You can only respond in a markdown code block.
    You must use 'print(<your result>)' to show the result at the end of your code.
    """

    base_template = """# Code Context:
    ```
    {context}
    ```
    # Expected Output:
    ```
    {output}
    ```
    Complete it using an API.
    You can only respond in a markdown code block.
    You must use 'print(<your result>)' to show the result at the end of your code."""

    rag_prompt_template = ChatPromptTemplate.from_messages([("system", system_template), ("user", rag_template)])
    base_prompt_template = ChatPromptTemplate.from_messages([("system", system_template), ("user", base_template)])
    parser = StrOutputParser()
    if args.RAG == 'no':
        print("use: base_prompt_template")
    else:
        print("use: rag_prompt_template")

    rag_chain = (rag_prompt_template | model | parser)
    base_chain = (base_prompt_template | model | parser)

    ## invoke
    if args.r == 'top1':
        result_path = f"{args.p}{'Base' if args.RAG == 'no' else 'RAG'}_{args.r}_{len(tasks)}_{args.model}_{args.opr}.jsonl"
    else:
        result_path = f"{args.p}{'Base' if args.RAG == 'no' else 'RAG'}_{len(tasks)}_{args.model}_{args.opr}.jsonl"
    if os.path.exists(result_path):
        print(f"{args.p}{'Base' if args.RAG == 'no' else 'RAG'}_{len(tasks)}_{args.model}_{args.opr}.jsonl already exists")
        return
    with open(task_path,'r') as f:
        tasks = json.loads(f.read())
        for task in tasks:
            # delete print() in ivy
            if args.p == 'ivy' or args.p == 'diffExampleIvy':
                lines = task['prompt'][0].split('\n')
                if 'print' in lines[-1]:
                    lines = lines[:-1]
                task['prompt'][0] = "\n".join(lines)
                
            text = None
            response_cnt = 0
            while text is None and response_cnt < 20:
                try:
                    if args.RAG == 'no':
                        query = {'context': task['prompt'][0], 'output': task['output'][0]}
                        text = base_chain.invoke(query)
                    else:
                        docs = format_docs(retrieved_docs[int(task['task_id'])]['contents'])
                        query = {'docs': docs, 'context': task['prompt'][0], 'output': task['output'][0]}
                        text = rag_chain.invoke(query)
                except Exception as e:
                    response_cnt += 1
                    print(f"{response_cnt}th failure: {e}")
            
            if args.p == 'ivy' or args.p == 'diffExampleIvy':
                lines = task['prompt'][0].split('\n')
                if 'print' in lines[-1]:
                    lines = lines[:-1]
                task['prompt'][0] = "\n".join(lines)
            if args.model != 'R1_QWen32B':
                text = outputFilter(text)
                record = dict(task_id=task['task_id'], completion=task['prompt'][0].replace('<code to complete>', text), response=text)
            else:
                record = dict(task_id=task['task_id'], completion=task['prompt'][0].replace('<code to complete>', outputFilter(text)), response=text)
            write_jsonl(result_path, [record], append=True)

if __name__ == "__main__":
    main()
