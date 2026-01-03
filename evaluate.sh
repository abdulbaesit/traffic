#!/bin/bash

# Loop over all run directories
for run_dir in Kaggle/run_*; do
    echo "Processing $run_dir ..."
    
    model_dir="$run_dir/models"

    # echo $model_dir
    # ---- Model 1: *_best.pth ----
    best_model=$(ls "$model_dir"/*_best.pth 2>/dev/null | head -n 1)
    
    if [ -z "$best_model" ]; then
        echo "❌ No *_best.pth found in $model_dir"
    else
        echo "➡ Running BEST model: $best_model"
        DISABLE_TQDM=1 python evaluate.py --model "$best_model" --multi-intersection --episodes 1 \
            > "$run_dir/best_log.txt" 2>&1
    fi

    # ---- Model 2: *_ep500.pth or fallback *_ep200.pth ----
    ep_model=""
    if ls "$model_dir"/*_ep500.pth >/dev/null 2>&1; then
        ep_model=$(ls "$model_dir"/*_ep500.pth | head -n 1)
    elif ls "$model_dir"/*_ep200.pth >/dev/null 2>&1; then
        ep_model=$(ls "$model_dir"/*_ep200.pth | head -n 1)
    fi

    if [ -z "$ep_model" ]; then
        echo "❌ No ep500 or ep200 model found in $model_dir"
    else
        echo "➡ Running EP model: $ep_model"
        python evaluate.py --model "$ep_model" --multi-intersection --episodes 1 \
            > "$run_dir/ep_log.txt" 2>&1
    fi

    echo "✔ Finished $run_dir"
    echo "-------------------------------------"
done

echo "🎉 All evaluations completed."
