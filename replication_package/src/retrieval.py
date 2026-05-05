import os, json
import pandas as pd
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.document_loaders import JSONLoader


def load_top1_docs(path):
    path += '.jsonl'
    with open(path, 'r') as f:
        tasks = f.readlines()
        tasks = [json.loads(x) for x in tasks]
    with open('temp.jsonl', 'w') as f:
        json.dump(tasks, f)

    loader = JSONLoader(
        file_path="./temp.jsonl",
        jq_schema=".[].contents[]",
        content_key="content",
    )
    data = loader.load()
    return data

def retrieve_and_compute(tasks, retriever, k_list):
    reciprocal_ranks = []
    recall = dict()
    for i in k_list:
        recall[str(i)] = 0
    for task in tasks:
        # docs = retriever.invoke(task['prompt'][0] + '\n' + task['output'][0])
        docs = retriever.invoke(task['intention'] + '\n' + task['output'][0])
        ranking = next((i + 1 for i, doc in enumerate(docs) if doc.metadata['seq_num'] == task['task_id'] + 1), None)    
        if ranking is None:
            reciprocal_ranks.append(0)    
        # assert(ranking is not None)
        else:
            reciprocal_ranks.append(1 / ranking)
        for i in k_list:
            if ranking is not None and ranking <= i:
                recall[str(i)] += 1
    mrr = sum(reciprocal_ranks) / len(tasks)
    recall_metrics = {f"recall@{k}": v / len(tasks) for k, v in recall.items()}
    return mrr, recall_metrics

def get_retriever(method, data, rag_path):
    if method != 'BM25':
        embedding_model = None
        if method == 'text':
            embedding_model = OpenAIEmbeddings(model='text-embedding-3-large', openai_api_base='your endpoint', openai_api_key='your key')
        elif method == 'gte':
            embedding_model = OpenAIEmbeddings(model='Alibaba-NLP/gte-Qwen2-7B-instruct', openai_api_base='http://localhost:8000/v1', openai_api_key="EMPTY")
        if os.path.exists(f'vectorDatabase/vector_{rag_path}_{method}'):
            vectorstore = Chroma(embedding_function=embedding_model, persist_directory=f'vectorDatabase/vector_{rag_path}_{method}')
        else:
            vectorstore = Chroma.from_documents(documents=data, 
                                                embedding=embedding_model,
                                                persist_directory=f'vectorDatabase/vector_{rag_path}_{method}')
        retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": len(data)})
    elif method == 'BM25':
        retriever = BM25Retriever.from_documents(documents=data, k=len(data))
    return retriever

def get_task_path(rag_type, project, inteniton=False):
    # task path
    if rag_type.endswith('Param') and project != 'pandas' and project != 'diffExampleIvy':
        task_path = f'{project}Tasks_moreParams'
    else:
        task_path = f'{project}Tasks'
    task_path += '_withIntention.jsonl' if inteniton else '.jsonl'
    return task_path

k_list = [1, 5, 10, 20, 100]
rag_opr_pairs = {'correct': None, 
                 'correctParam': None, 
                 'dirty': ['noExample', 'noParam', 'noDescription', 'addPrefix', 'synonyms'], 
                 'dirtyParam': ['insertParamName', 'newParamName']
                 }
df_result = None
for model_type in ["BM25"]:
    for project in ['polars']: # , 'geopandas', 'ivy', 'diffExampleIvy', 'pandas' 'ibis', 'polars'
        for rag_type in rag_opr_pairs.keys():
            # task path
            task_path = get_task_path(rag_type, project, True)
            print(task_path)

            if rag_type.startswith('correct'):
                with open(task_path, 'r') as f:
                    tasks = json.load(f)
                # rag path
                rag_path = f"{project}RetrivalResults_top1_{len(tasks)}"
                if rag_type.startswith('dirty'):
                    rag_path += '_' + opr
                data = load_top1_docs(rag_path)

                # retriever
                retriever = get_retriever(model_type, data, rag_path)

                mrr, recall_metrics = retrieve_and_compute(tasks, retriever, k_list)
                results = {"group": rag_type, "model": model_type, "project": project, "total": len(data), "mrr": [mrr], **recall_metrics}
                if df_result is None:
                    df_result = pd.DataFrame(results)
                else:
                    df_result = pd.concat([df_result, pd.DataFrame(results)], axis=0, ignore_index=True)
            else:
                for opr in rag_opr_pairs[rag_type]:
                    # task path
                    task_path = get_task_path(rag_type, project, True)

                    with open(task_path, 'r') as f:
                        tasks = json.load(f)
                    # rag path
                    rag_path = f"{project}RetrivalResults_top1_{len(tasks)}"
                    if rag_type.startswith('dirty'):
                        rag_path += '_' + opr
                    data = load_top1_docs(rag_path)

                    # retriever
                    retriever = get_retriever(model_type, data, rag_path)

                    mrr, recall_metrics = retrieve_and_compute(tasks, retriever, k_list)
                    results = {"group": rag_type + '-' + opr, "model": model_type, "project": project, "total": len(data), "mrr": [mrr], **recall_metrics}
                    if df_result is None:
                        df_result = pd.DataFrame(results)
                    else:
                        df_result = pd.concat([df_result, pd.DataFrame(results)], axis=0, ignore_index=True)

            df_result.to_excel('./RQ1_bm25.xlsx', index=False)
df_result.to_excel('./RQ1_bm25.xlsx', index=False)
