import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="")

    # datasets
    parser.add_argument('--root_dir', type=str, default='../datasets')
    parser.add_argument('--dataset', type=str, default='r2r', choices=['r2r', 'r4r'])
    parser.add_argument('--output_dir', type=str, default='../datasets/R2R/exprs/gpt-3.5-turbo', help='experiment id')
    # parser.add_argument('--output_dir', type=str, default='../datasets/R2R/exprs/LlaMA-2-13b-test', help='experiment id')
    parser.add_argument('--seed', type=int, default=0)

    # Agent
    parser.add_argument('--temperature', type=float, default=0.0, help='temperature for llm')
    parser.add_argument('--llm_model_name', type=str, default='gpt-3.5-turbo', help='llm model name')
    # parser.add_argument('--llm_model_name', type=str, default='gpt-4', help='llm model name')
    # parser.add_argument('--llm_model_name', type=str, default='LlaMA-2-13b', help='llm model name')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--max_iterations', type=int, default=10)

    # General config
    parser.add_argument('--iters', type=int, default=10, help='number of iterations to run')
    # parser.add_argument('--iters', type=int, default=None, help='number of iterations to run')
    parser.add_argument('--max_scratchpad_length', type=int, default=1000, help='max number of steps in an episode')
    parser.add_argument('--test', action='store_true', default=False)
    # parser.add_argument('--val_env_name', type=str, default='R2R_val_unseen_instr_0')
    # parser.add_argument('--val_env_name', type=str, default='R2R_val_unseen_instr_1')
    # parser.add_argument('--val_env_name', type=str, default='R2R_val_unseen_instr_2')
    # parser.add_argument('--val_env_name', type=str, default='R2R_val_unseen_instr_3')
    # parser.add_argument('--val_env_name', type=str, default='R2R_val_unseen_instr_4')
    parser.add_argument('--val_env_name', type=str, default='R2R_val_unseen_instr')

    parser.add_argument('--load_instruction', action='store_true', default=True)
    parser.add_argument('--load_action_plan', action='store_true', default=True)

    parser.add_argument('--use_relative_angle', action='store_true', default=True)
    parser.add_argument('--use_history_chain', action='store_true', default=False)
    parser.add_argument('--use_tool_chain', action='store_true', default=False)
    parser.add_argument('--use_navigable', action='store_true', default=False)
    parser.add_argument('--use_single_action', action='store_true', default=True)

    # KM-Nav config
    parser.add_argument('--use_km_nav', action='store_true', default=False)
    parser.add_argument('--use_knowledge_library', action='store_true', default=False)
    parser.add_argument('--use_reflection_agent', action='store_true', default=False)
    parser.add_argument('--use_inductive_agent', action='store_true', default=False)
    parser.add_argument('--knowledge_file', type=str, default=None)
    parser.add_argument('--knowledge_top_k', type=int, default=5)
    parser.add_argument('--knowledge_min_score', type=float, default=0.05)
    parser.add_argument('--knowledge_alpha', type=float, default=0.55)
    parser.add_argument('--reflection_trigger_token', type=str, default='-1')
    parser.add_argument('--reflection_max_steps', type=int, default=2)
    parser.add_argument('--induction_success_margin', type=float, default=3.0)

    parser.add_argument('--detailed_output', action='store_true', default=True)

    # parser.add_argument('--valid_file', type=str, default='../datasets/R2R/exprs/4-R2R_val_unseen_instr/4-R2R_val_unseen_instr.json', help='valid file name')
    parser.add_argument('--valid_file', type=str, default=None, help='valid file name')

    args, _ = parser.parse_known_args()

    args = postprocess_args(args)

    return args


def postprocess_args(args):
    ROOTDIR = args.root_dir

    if args.use_km_nav:
        args.use_knowledge_library = True
        args.use_reflection_agent = True
        args.use_inductive_agent = True

    if args.use_inductive_agent:
        args.use_knowledge_library = True

    if args.knowledge_file is None:
        args.knowledge_file = os.path.join(ROOTDIR, 'R2R', 'km_nav_knowledge.json')
    elif not os.path.isabs(args.knowledge_file):
        args.knowledge_file = os.path.join(ROOTDIR, args.knowledge_file)

    # Setup input paths
    args.obs_dir = os.path.join(ROOTDIR, 'R2R', 'observations_list_summarized')
    args.obs_summary_dir = os.path.join(ROOTDIR, 'R2R', 'observations_summarized')
    args.obj_dir = os.path.join(ROOTDIR, 'R2R', 'objects_list')

    args.connectivity_dir = os.path.join(ROOTDIR, 'R2R', 'connectivity')
    args.scan_data_dir = os.path.join(ROOTDIR, 'Matterport3D', 'v1_unzip_scans')

    args.anno_dir = os.path.join(ROOTDIR, 'R2R', 'annotations')
    args.navigable_dir = os.path.join(ROOTDIR, 'R2R', 'navigable')

    # Build paths
    args.log_dir = os.path.join(args.output_dir, 'logs')
    args.pred_dir = os.path.join(args.output_dir, 'preds')

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.pred_dir, exist_ok=True)

    return args

