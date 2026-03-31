import argparse
import yaml
import os
import json

def main(blockgs_info):
    print("merging blockgs_info")
    result_path=blockgs_info["result_path"]
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    block_count=len(blockgs_info["partition_list"])

    result_json={}
    result_json["num_blocks"]=block_count
    for i in range(block_count):
        json_path=os.path.join(blockgs_info["partition_list"][i],"block_info.json")
        with open(json_path, 'r', encoding='utf-8') as f:
            json_data=json.load(f)
            result_json[str(i)]=json_data

    with open(result_path, 'w') as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruction Process of View-based Gaussian Splating.")
    parser.add_argument("--config", "-c", type=str, default="../configs/merge_block_gaussian.yaml", help="config filepath")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as yaml_file:
        blockgs_info = yaml.safe_load(yaml_file)
        print(blockgs_info)
    main(blockgs_info)



