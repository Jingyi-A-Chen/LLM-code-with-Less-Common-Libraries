# Artifact of Paper *''When Retrieval Augmentation Meets API Documentation: Can LLMs Code with Less-Common Libraries?''*

This is the artifact of the TOSEM paper titled ''*When Retrieval Augmentation Meets API Documentation: Can LLMs Code with Less-Common Libraries?*''. It includes [the supplementary results of the paper](#supplementary-results), as well as [the prompts](#prompts), [source data, and scripts to reproduce the study](#replication-package).



## Contents

- **Supplementary Results:** [The supplementary results of the paper](#supplementary-results)
- **Prompts:** [The prompts used to complete codes, mutate documents, etc.](#prompts)
- **Replication Package:** [The source data and scripts to reproduce the study](#replication-package)



## Supplementary Results

Due to the limited space, we do not provide all results in the paper. Here we supplement the additional results. These results show consistent trends of the ones shown in the paper and support the conclusion discussed in the paper.

- Transition of Pass and Failure of RAG with four studied LLMs (mentioned in RQ1, Section 4.1.3)  
  - [GPT-4o-mini](./supplementary_results/gpt4o_mini@all.pdf)  
  - [Qwen7B](./supplementary_results/QWen7B@all.pdf)  
  - [Qwen32B](./supplementary_results/QWen32B@all.pdf)  
  - [DSCoder](./supplementary_results/DPS_coder@all.pdf)  

- MRR values of three retrievers (mentioned in RQ3, Section 4.3)  
  - [Retrieval Results](./supplementary_results/retrieval_results.csv) 

- End-to-end performance under different noise on each library (mentioned in RQ4, Section 4.4.3; also the raw data for RQ2, Section 4.2)  
  - [End-to-End Performance (Specific Pass Rate Values) on Each Library](./supplementary_results/end-to-end_pass_rate_against_different_noises.csv) 

- Details about the task where more diverse examples help guide LLMs to use `ivy.conv1d_transpose` API correctly (mentioned in RQ5, Section 4.5.4) 
  - [Details](./supplementary_results/Diverse_examples.md)



## Prompts

### Prompt for Code Completion Tasks (mentioned in Sections 3.1 and 3.2.3)

**System message:**
````md
As an expert in Python programming, you can solve a code completion problem using APIs. 
Before the problem, I will give you some documents of APIs to help you finish the task. But not all of these documents are useful. You should refer to those that are relevant to the problem and ignore those useless. And you must faithfully follow the documents that you find useful.
I will give a code snippet where one of the lines is <code to complete>, and an expected output of this code.
You should infer code intent based on code context and output. Then complete it using an API and print the result.
You must not change the context, just fill in <code to complete>.
You can only respond a code to complete. DO NOT respond any code context.
You must use 'print(<your result>)' to show the result at the end of your code.
You must respond in a markdown code block. You can only respond one block of Python script.
````
**User message:**
````md
There are API documents:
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
````
The *docs* will be replaced with documents retrieved by the RAG system.   
The *context* will be replaced with the code context of the PBE task. For example:
````
import ivy
x = ivy.array([1, 2, 3])
y = ivy.array([4, 5, 6])
<code to complete>
````
The *output* will be replaced with the expected output. 



### Prompts for Mutation (mentioned in Section 3.4)

**Add a new parameter:**
`````python
info_old = """Index.argmin(axis=None, *args, **kwargs)
Return int position of the smallest value in the Series.
**axis**: 
	({{None}}) Unused. Parameter needed for compatibility with DataFrame.

***args, **kwargs**: 
	() Additional arguments and keywords for compatibility with NumPy."""

info_new = """Index.argmin(axis=None, skipna=True, *args, **kwargs)
Return int position of the smallest value in the Series.
**axis**: 
	({{None}}) Unused. Parameter needed for compatibility with DataFrame.

**skipna**: 
	(bool, default True) Exclude NA/null values when showing the result.

***args, **kwargs**: 
	() Additional arguments and keywords for compatibility with NumPy."""

mutate_system = f"""I will give you a function signature from a document. Please insert a non-existing parameter to it. For example:
I give you a document:
```
{info_old}
```
So your response should be:
```
{info_new}
```
You should insert names that look like they would appear in the current API. 
It is not necessary to use the same parameter names as in the example.
You must not set a default value for the inserted name."""

mutate_user = """# function signature:
```
{doc_source}
```"""

mut_template = ChatPromptTemplate.from_messages(
 [("system", mutate_system), ("user", mutate_user)]
)
`````

**Rename parameters:**
`````python
info_old = """Index.memory_usage(deep=False)
Memory usage of the values.
**deep**: 
	(bool, default False) Introspect the data deeply, interrogate\nobject dtypes for system-level memory consumption."""

info_new = """Index.memory_usage(deeply=False)
Memory usage of the values.
**deeply**: 
	(bool, default False) Introspect the data deeply, interrogate\nobject dtypes for system-level memory consumption."""

mutate_system = f"""I will give you a function signature from a document. Please change the parameter names in it. For example:
I give you a document:
```
{info_old}
```
So your response should be:
```
{info_new}
```
You should change the parameter names to other names that look like they would appear in the current API. 
It is not necessary to use the same parameter names as in the example."""

mutate_user = """# function signature:
```
{doc_source}
```"""

mut_template = ChatPromptTemplate.from_messages(
 [("system", mutate_system), ("user", mutate_user)]
)
`````



## Replication Package

The source data and scripts to reproduce the study are available in the folder `replication_package`.

*Contents:*
```
├───tasks               # all the API documents and corresponding code completion tasks we collected and preprocessed (the constructed dataset)
├───retrieval_results   # raw result of retrieval phase
├───generation_results  # raw result of generation phase
└───src                 # one-click bash scripts to run the generation and Python source files
```
