#
#    `nohup ./scripts/eval-darkflow_nshot.sh --data_numpy_dir=./data/cicdarknet/cache/1 --train_log_dir=./data/cicdarknet/logs/torch_nshot > eval-darkflow_cicdarknet_nshot.log 2>&1 &`
#
./scripts/eval-darkflow_1shot.sh --samples_transformer=35 --samples_cnn=70 --eval_batch_size=210 --num_labels=7 \
  --train_dataset='cicdarknet:0-6' --test_dataset='cicdarknet:0-6' --eval_datasets='cicdarknet' \
  --use_variable_proto \
  --use_darkflow --flows_shape=3,30 --shared_input_dim=3 \
  --num_newold_flows=1 \
  --gpus=0 $@
