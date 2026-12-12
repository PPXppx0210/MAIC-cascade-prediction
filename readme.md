MAIC Supplementary Material and Code

This package contains the code paths used by MAIC in the AAAI 2027 anonymous submission.

Directory layout

Pretraining the distilled interest classifier
Contains the fixed split script, Qwen2.5-7B LoRA teacher training, one-shot DKD student distillation, and the student inference script used to assign interest distributions to cascade posts. The Toutiao source JSONL file is not included in this package due to the submission file-size limit.

IHDG Construction
Contains the social-text exporter, shared graph-construction implementation, and the Weibo/Twitter dataset entry scripts. These scripts consume the student classifier outputs and build interest-aware heterogeneous diffusion graphs with confidence threshold 0.2 and a 7-day temporal window.

cascade-modeling
Contains the MAIC cascade prediction model and a narrowed training entry. The training script supports the residual coordinator with feedback configuration used for the Weibo and Twitter experiments.

data
Contains the Weibo-Aminer and Twitter-Huangxin cascade splits, user-index files, and social edges.

Main command sequence

1. Split the Toutiao classifier data:

cd "Pretraining the distilled interest classifier"
python split_data.py --output-dir . --seed 42

The split script expects the Toutiao source JSONL file at toutiao_json_full.jsonl by default. A different local path can be specified with --data-input.

2. Train the LoRA teacher:

python train_teacher_lora.py --train-file train.jsonl --val-file val.jsonl --output-dir /path/to/checkpoints/teacher_qwen7b_lora_cls

3. Train the distilled student:

python train_student_oneshot_dkd.py --use-existing-split --checkpoint-root /path/to/checkpoints --teacher-lora-dir teacher_qwen7b_lora_cls/best --save-dir student_qwen05b_distill_lora_teacher_oneshot_dkd

4. Export the social-text classifier inputs from the training cascades:

cd "../IHDG Construction"
python export_social_text_jsonl.py

This writes result_twitter.jsonl and result_weibo.jsonl to the package root from data/Twitter-Huangxin/train.data and data/Weibo-Aminer/train.data.

5. Assign interest distributions to cascade posts:

cd "../Pretraining the distilled interest classifier"
python classify_social_topics_student.py --checkpoint /path/to/checkpoints/student_qwen05b_distill_lora_teacher_oneshot_dkd/global_best/student_model.pt

6. Build IHDGs:

cd "../IHDG Construction"
python preprocess_student_weibo.py --semantic-threshold 0.2 --window-days 7
python preprocess_student_twitter.py --semantic-threshold 0.2 --window-days 7

7. Train MAIC:

cd "../cascade-modeling"
python src/train_series.py --dataset Weibo-Aminer --tensorboard-log imgnn-wb-student020-ws7-agent_feedback_residual_residual --topic-graph-file topic_student_qwen05b/wb_student_topic_graph_score0p2_windowsize7.data
python src/train_series.py --dataset Twitter-Huangxin --tensorboard-log imgnn-tw-student020-ws7-agent_feedback_residual_residual --topic-graph-file topic_student_qwen05b/tw_student_topic_graph_score0p2_windowsize7.data

Configuration

cascade-modeling/src/config.ini points to ../data by default. The expected cascade files are train.data, valid.data, test.data, edges.data, u2idx.data, idx2u.data, and the topic graph file produced by IHDG Construction.

Randomness

The default random seed is 42 for data splitting, teacher training, student distillation, IHDG construction, and cascade-model training. The seed is exposed through --seed, --split-seed, or --random-seed where applicable.

