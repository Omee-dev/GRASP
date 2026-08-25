# for CHUNK_ID in {0..11}
# do
#   python framework_v0_3_able_step2_3_watsonx.py \
#     --dataset_name MHQATT-HYBRIDQA \
#     --model_name granite3_3_8b_it \
#     --chunk_id $CHUNK_ID \
#     --total_chunks 12 &
# done

for CHUNK_ID in {0..11}
do
  python framework_v0_3_able_step2_3_watsonx.py \
    --dataset_name MHQATT-HYBRIDQA \
    --model_name llama3_1_8b_it \
    --chunk_id $CHUNK_ID \
    --total_chunks 12 &
done

# python framework_v0_3_able_step2_3_watsonx.py \
#   --dataset_name MHQATT-HYBRIDQA \
#   --model_name llama3_1_8b_it \
#   --chunk_id 1 \
#   --total_chunks 12 &

# python framework_v0_3_able_step2_watsonx.py \
#   --dataset_name MHQATT-HYBRIDQA \
#   --model_name llama3_1_8b_it \
#   --chunk_id 2 \
#   --total_chunks 6 &

# python framework_v0_3_able_step2_watsonx.py \
#   --dataset_name MHQATT-HYBRIDQA \
#   --model_name llama3_1_8b_it \
#   --chunk_id 4 \
#   --total_chunks 6 &
