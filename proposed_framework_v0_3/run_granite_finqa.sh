# for CHUNK_ID in {0..8}
# do
#   python framework_v0_3_able_step1_watsonx.py \
#     --dataset_name MHQATT-FINQA \
#     --model_name granite3_3_8b_it \
#     --chunk_id $CHUNK_ID \
#     --total_chunks 9 &
# done

# for CHUNK_ID in {0..8}
# do
#   python framework_v0_3_able_step1_watsonx.py \
#     --dataset_name MHQATT-FINQA \
#     --model_name llama3_1_8b_it \
#     --chunk_id $CHUNK_ID \
#     --total_chunks 9 &
# done

# Rerun of interrupted runs
python framework_v0_3_able_step1_watsonx.py \
  --dataset_name MHQATT-FINQA \
  --model_name llama3_1_8b_it \
  --chunk_id 3 \
  --total_chunks 9 &

  python framework_v0_3_able_step1_watsonx.py \
  --dataset_name MHQATT-FINQA \
  --model_name llama3_1_8b_it \
  --chunk_id 8 \
  --total_chunks 9 &