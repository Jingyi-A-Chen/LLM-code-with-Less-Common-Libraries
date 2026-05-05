import json, subprocess, argparse, os
from typing import Iterable, Dict
import pandas as pd
import gzip
from concurrent.futures import ThreadPoolExecutor, as_completed

print_prefix = "import pandas as pd\npd.set_option('display.max_rows', None)\npd.set_option('display.max_columns', None)\npd.set_option('display.max_colwidth', None)\npd.set_option('display.width', None)\n"
your_env_path = "your path"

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

def addPrint(code: str):
    lines = code.split('\n')
    end_line = lines[-1]
    num_space = 0
    for i in range(len(end_line)):
        if end_line[i] != ' ':
            num_space = i
            break
    lines[-1] = " "*num_space + "result = " + end_line.strip()
    lines.append('print(result)')
    return '\n'.join(lines)

def execute_code(code: str, python_path: str):
    try:
        process = subprocess.run([python_path, '-c', code], capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired as e:
        print("TimeoutError")
        return None
    if process.returncode == 0:
        return process.stdout
    else:
        return None

def check_result(result_path, problem_path, project='polars', check_mutate=False):
    with open(problem_path, 'r') as f:
        tasks = json.load(f)
    with open(result_path, 'r') as f:
        llm_results = f.readlines()
        llm_results = [json.loads(line) for line in llm_results]

    acc, err, fail_run, targetIncluded = [], [], [], []

    def process_result(index, llm_result):
        llm_res = llm_result['completion']
        if check_mutate and llm_result['target_name'] in llm_res:
            targetIncluded.append(index)
        try:
            python_path = f"{your_env_path}/envs/{project}/bin/python"
            gt_code = tasks[int(llm_result['task_id'])]['prompt'][0].replace('<code to complete>', tasks[int(llm_result['task_id'])]['ground_truth'][0])
            if project == 'ibis' or project == 'geopandas':
                gt_out = execute_code(addPrint(print_prefix + gt_code), python_path)
                process = subprocess.run([python_path, '-c', print_prefix + llm_res], capture_output=True, text=True, timeout=15)
            else:
                gt_out = tasks[int(llm_result['task_id'])]['output'][0]
                process = subprocess.run([python_path, '-c', llm_res], capture_output=True, text=True, timeout=15)
            if process.returncode == 0:
                result_repr = process.stdout
                if result_repr == gt_out: #tasks[int(llm_result['task_id'])]['output'][0]:
                    return index, True, None
                else:
                    return index, False, 'err'
            else:
                return index, False, 'fail'
        except subprocess.TimeoutExpired:
            return index, False, 'timeout'

    with ThreadPoolExecutor(max_workers=32) as executor: 
        futures = [executor.submit(process_result, i, res) for i, res in enumerate(llm_results)]

        for future in as_completed(futures):
            index, passed, reason = future.result()
            if passed:
                acc.append(index)
                llm_results[index]['pass'] = True
            else:
                if reason == 'err':
                    err.append(index)
                elif reason == 'fail':
                    fail_run.append(index)
                elif reason == 'timeout':
                    fail_run.append(index)
                llm_results[index]['pass'] = False
                llm_results[index]['reason'] = reason

    return llm_results, acc, err, fail_run, targetIncluded

def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument('--model', type=str, required=True, choices=['gpt4o_mini', 'QWen7B', 'QWen32B', 'DPS_coder', 'R1_QWen32B'])
    parser.add_argument('--opr', type=str, required=False, choices=['insertParamName', 'newParamName', 'noExample', 'noParam', 'noDescription', 'addPrefix', 'synonyms', 'onlyExample', 'codeSynonyms', 'codePrefix'])
    parser.add_argument('--r', type=str, required=True, choices=['BM25', 'top1'])
    parser.add_argument('--p', type=str, required=True, choices=['pandas', 'ibis', 'geopandas', 'ivy', 'polars', 'diffExampleIvy'])
    parser.add_argument('--RAG', type=str, required=True, choices=['no', 'correct', 'correctParam', 'dirty', 'dirtyParam'])
    parser.add_argument('--intention', type=bool, required=False, choices=[True, False])
    
    args = parser.parse_args()
    print(f"{args}\n****************\n")
    opr_category_mapping = dict()
    for opr in ['noExample', 'noParam', 'noDescription', 'onlyExample']:
        opr_category_mapping[opr] = '10-engineeering opr'
    for opr in ['insertParamName', 'newParamName']:
        opr_category_mapping[opr] = '12-api-param opr'
    for opr in ['addPrefix', 'synonyms']:
        opr_category_mapping[opr] = '11-api-name opr'
    for opr in ['codeSynonyms', 'codePrefix']:
        opr_category_mapping[opr] = '14-mutate-example'


    if args.RAG.endswith('Param') and args.p != 'pandas' and args.p != 'diffExampleIvy':
        task_path = f'{args.p}Tasks_moreParams'
    else:
        task_path = f'{args.p}Tasks'
    task_path += '_withIntention.jsonl' if args.intention else '.jsonl'
    with open(task_path, 'r') as f:
        tasks = json.load(f)
        f.close()

    ## RAG
    # rag path
    if args.r == 'BM25':
        if args.intention:
            args.r = 'byIntention_' + args.r
        else:
            args.r = 'byPBEQuery_' + args.r
    if args.RAG == 'no':
        rag_path = None
    else:
        rag_path = f"{args.p}RetrivalResults_{args.r}_{len(tasks)}"
        if args.opr is not None: # and args.opr != 'addPrefix' and args.opr != 'synonyms':
            assert(args.RAG == 'dirty' or args.RAG == 'dirtyParam')
            rag_path += '_' + str(args.opr)
        rag_path += '.jsonl'
        
    # compute retrival acc
    retrieved_json_format = []
    if args.RAG != 'no':
        with open(rag_path, 'r') as f:
            retrieved_json_format = f.readlines()
            retrieved_json_format = [json.loads(x) for x in retrieved_json_format]
            f.close()
        acc_retrieve = []
        for item in retrieved_json_format:
            doc_list = [x['doc_id'] for x in item['contents']]
            if item['task_id'] in doc_list:
                acc_retrieve.append(item['task_id'])
        print(f"correcly retrieved: {len(acc_retrieve)}")

    # run and check
    if args.r == 'top1':
        pre_path = f"{args.p}{'Base' if args.RAG == 'no' else 'RAG'}{'_Intention' if args.intention else ''}_{args.r}_{len(tasks)}_{args.model}_{args.opr}"
    else:
        pre_path = f"{args.p}{'Base' if args.RAG == 'no' else 'RAG'}{'_Intention' if args.intention else ''}_{len(tasks)}_{args.model}_{args.opr}"
    # skip existing results
    if os.path.exists(f"{args.p}_report/{pre_path}.log"):
        print(f"{args.p}_report/{pre_path}.log already exists.")
        return
    llm_results, acc, err, fail_run, targetIncluded = check_result(f"{pre_path}.jsonl", problem_path=task_path, project=args.p if args.p != 'diffExampleIvy' else 'ivy')
    print(len(acc), len(err), len(fail_run), len(targetIncluded))
    with open(f"{args.p}_report/{pre_path}.log", 'w') as f:
        f.write(f"accuracy: {len(acc)}; wrong answer: {len(err)}; fail: {len(fail_run)};")
        f.write("\n")
        f.close()
    write_jsonl(f"{pre_path}.jsonl", llm_results, append=False)

    # write into excel
    to_append = {'group': [opr_category_mapping[args.opr] if args.RAG.startswith('dirty') else args.RAG],
                'rag_type': [args.opr if args.RAG.startswith('dirty') else args.RAG],
                'LLM': [args.model],
                'correct': [len(acc)],
                'wrong': [len(err)],
                'failed': [len(fail_run)]}
    excel_path = f"{args.p}_report/{args.p}_result{'_' + args.r if args.r == 'top1' else ''}{'_intention' if args.intention else ''}.xlsx"
    if os.path.exists(excel_path):
        df_result = pd.read_excel(excel_path, index_col=None)
        df_result = pd.concat([df_result, pd.DataFrame(to_append)], axis=0, ignore_index=True)
    else:
        df_result = pd.DataFrame(to_append)

    # calculate correctly retrieved only
    if args.RAG == 'no' or args.r == 'top1':
        df_result.to_excel(excel_path, index=False)
        return
    acc, err, fail_run, targetIncluded = [], [], [], []

    with open(f"{pre_path}.jsonl", 'r') as f:
        json_file = f.readlines()
        json_file = [json.loads(x) for x in json_file]
        for i in range(len(json_file)):
            if i not in acc_retrieve: #or i not in with_params:
                continue
            if json_file[i]['pass'] == True:
                acc.append(json_file[i]['task_id'])
            elif json_file[i]['reason'] == 'err':
                err.append(json_file[i]['task_id'])
            elif json_file[i]['reason'] == 'fail':
                fail_run.append(json_file[i]['task_id'])
        f.close()
    print(len(acc), len(err), len(fail_run), len(targetIncluded))
    with open(f"{args.p}_report/{pre_path}.log", 'a') as f:
        f.write(f"accuracy: {len(acc)}; wrong answer: {len(err)}; fail: {len(fail_run)};")
        f.close()

    to_append = {'group': [opr_category_mapping[args.opr] if args.RAG.startswith('dirty') else args.RAG],
                'rag_type': [(args.opr if args.RAG.startswith('dirty') else args.RAG) + "[in retrieved]"],
                'LLM': [args.model],
                'correct': [len(acc)],
                'wrong': [len(err)],
                'failed': [len(fail_run)]}
    df_result = pd.concat([df_result, pd.DataFrame(to_append)], axis=0, ignore_index=True)
    df_result.to_excel(excel_path, index=False)

if __name__ == "__main__":
    main()
