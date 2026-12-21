# Call from the project root directory:
#
#    `./scripts/darkflow_nshot.sh --data_numpy_dir=<darkflow_cache> --train_log_dir=<output_path>`
#
# e.g.
#    `nohup ./scripts/darkflow_nshot.sh --data_numpy_dir=./data/cicdarknet/cache/0 --train_log_dir=./data/cicdarknet/logs/torch_nshot > darkflow_cicdarknet_nshot.log 2>&1 &`
#
./scripts/darkflow_1shot.sh --samples_transformer=35 --samples_cnn=70 --num_labels=7 \
  --train_dataset='cicdarknet:0-6' --test_dataset='cicdarknet:0-6' --eval_datasets='cicdarknet' \
  --use_variable_proto \
  --use_darkflow --flows_shape=3,32 --shared_input_dim=3 \
  --newold_flows=1 \
  --nosimulate_nagle --nosimulate_packet_shift --nosimulate_packet_loss \
  --tcpsim_target_seq_len=32 --simulation_seeds=2026,2026 --simulation_samples_perclass=6 \
  --gpus=0 $@
