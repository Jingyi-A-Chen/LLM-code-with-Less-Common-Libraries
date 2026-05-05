for retrival in 'BM25'; do
    for model in 'QWen32B' 'QWen7B' 'gpt4o_mini' 'DPS_coder'; do
        for project in 'ibis' 'geopandas' 'ivy' 'polars'; do
            for RAG in 'dirtyParam'; do
                for opr in 'newParamName' 'insertParamName'; do
                    echo "python ./generation.py --model=$model --r=$retrival --p=$project --RAG=$RAG --opr=$opr"
                    python ./generation.py --model=$model --r=$retrival --p=$project --RAG=$RAG --opr=$opr
                done
            done
            for RAG in 'no' 'correctParam' 'correct' 'dirty'; do
            # for RAG in 'no'; do
                if [ $RAG = 'dirty' ]; then
                    for opr in 'noExample' 'noParam' 'noDescription' 'addPrefix' 'synonyms'; do
                        echo "python ./generation.py --model=$model --r=$retrival --p=$project --RAG=$RAG --opr=$opr"
                        python ./generation.py --model=$model --r=$retrival --p=$project --RAG=$RAG --opr=$opr
                    done
                else
                    echo "python ./generation.py --model=$model --r=$retrival --p=$project --RAG=$RAG"
                    python ./generation.py --model=$model --r=$retrival --p=$project --RAG=$RAG
                fi
            done
        done
    done
done
