def outputFilter(output):
    if output is None:
        return 'None'
    flag = False
    lines = output.split('\n')
    result = ''
    for line in lines:
        if "```" in line:
            if flag:
                return result
            else:
                flag = True
        elif flag:
            result += line + '\n'
    return 'None'


def format_docs(docs):
    return "\n".join(f"\n\n#document {idx}: \n {doc['content']}" for idx, doc in enumerate(docs))
