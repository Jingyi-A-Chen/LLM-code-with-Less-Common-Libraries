for project in 'ibis' 'ivy' 'geopandas'; do #'ibis' 'ivy' 'geopandas' 'pandas' 'diffExampleIvy' 'polars'
# for project in 'diffExampleIvy'; do
    for retrival in 'BM25'; do
        for model in 'QWen32B' 'DPS_coder'; do #'gpt4o_mini' 'QWen7B' 'QWen32B'
            for RAG in 'dirtyParam'; do
                for opr in 'newParamName' 'insertParamName'; do
                    echo "python ./check.py --model=$model --r=$retrival --p=$project --RAG=$RAG --opr=$opr"
                    python ./check.py --model=$model --r=$retrival --p=$project --RAG=$RAG --opr=$opr
                done
            done
            for RAG in 'correct' 'dirty' 'correctParam'; do #'dirty' 'correctParam'
            # for RAG in 'no'; do
                if [ $RAG = 'dirty' ]; then
                for opr in 'noExample' 'noParam' 'noDescription' 'addPrefix' 'synonyms'; do
                        echo "python ./check.py --model=$model --r=$retrival --p=$project --RAG=$RAG --opr=$opr"
                        python ./check.py --model=$model --r=$retrival --p=$project --RAG=$RAG --opr=$opr
                    done
                else
                    echo "python ./check.py --model=$model --r=$retrival --p=$project --RAG=$RAG "
                    python ./check.py --model=$model --r=$retrival --p=$project --RAG=$RAG
                fi
            done
        done
    done
done
