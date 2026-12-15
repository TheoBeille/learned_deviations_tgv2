# all the checkpoints used by paper.ipynb: 10x10 models on GPU 0, 30x30 models on GPU 1 (in parallel)
cd $(dirname $0)
train() {   # GPU, then the options of main.py
    gpu=$1; shift
    name=$(echo "10 $*" | tr ' ' '_')
    CUDA_VISIBLE_DEVICES=$gpu /home/beille/venv/bin/python main.py "$@" > train_$name.log 2>&1
}
(for run in "" "nosafe" "x"; do train 0 $run; done) &
(for run in "30" "30 nosafe"; do train 1 $run; done) &
wait
