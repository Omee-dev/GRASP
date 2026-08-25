# for CHUNK_ID in {0..5}
# do
#   python framework_v0_3_able_step3_watsonx.py \
#     --dataset_name MHQATT-HYBRIDQA \
#     --model_name granite3_3_8b_it \
#     --chunk_id $CHUNK_ID \
#     --total_chunks 6 &
# done

for CHUNK_ID in {0..5}
do
  python framework_v0_3_able_step3_watsonx.py \
    --dataset_name MHQATT-HYBRIDQA \
    --model_name llama3_1_8b_it \
    --chunk_id $CHUNK_ID \
    --total_chunks 6 &
done
