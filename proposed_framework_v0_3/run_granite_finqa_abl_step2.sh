# for CHUNK_ID in {0..8}
# do
#   python framework_v0_3_able_step2_watsonx.py \
#     --dataset_name MHQATT-FINQA \
#     --model_name granite3_3_8b_it \
#     --chunk_id $CHUNK_ID \
#     --total_chunks 9 &
# done

for CHUNK_ID in {1..8}
do
  python framework_v0_3_able_step2_watsonx.py \
    --dataset_name MHQATT-FINQA \
    --model_name llama3_1_8b_it \
    --chunk_id $CHUNK_ID \
    --total_chunks 9 &
done


# python framework_v0_3_able_step2_watsonx.py \
#   --dataset_name MHQATT-FINQA \
#   --model_name granite3_3_8b_it \
#   --chunk_id 3 \
#   --total_chunks 9 &

# python framework_v0_3_able_step2_watsonx.py \
#   --dataset_name MHQATT-FINQA \
#   --model_name granite3_3_8b_it \
#   --chunk_id 4 \
#   --total_chunks 9 &