#!/bin/bash
# Fetch weights and RoboTwin assets into /work/hdd/bjtk/rsonker/wam (resumable).
P=/work/hdd/bjtk/rsonker/wam
dl() {  # dl <repo> <files...> [--repo-type dataset] --local-dir <dir>
  local repo=$1 kind="" dir="" files=() f k; shift
  while [ $# -gt 0 ]; do case $1 in --repo-type) kind=datasets/; shift 2;; --local-dir) dir=$2; shift 2;; *) files+=("$1"); shift;; esac; done
  for f in "${files[@]}"; do
    [ -s "$dir/$f" ] && continue
    mkdir -p "$dir/$(dirname "$f")"
    for k in $(seq 1 60); do curl -sfL -C - --connect-timeout 20 --speed-limit 200000 --speed-time 30 -o "$dir/$f.part" "https://huggingface.co/$kind$repo/resolve/main/$f" && { mv "$dir/$f.part" "$dir/$f"; break; }; sleep 3; done
    [ -s "$dir/$f" ] && echo "OK $f $(du -h "$dir/$f" | cut -f1)" || echo "DL_FAIL $repo $f"
  done
}
dl jiajun0613/Efficient-WAM_RoboTwin Efficient-WAM-RT/Efficient-WAM-RT_stage3.pt Efficient-WAM-RT/Efficient-WAM-RT_action_stats.json --local-dir $P/ckpt
dl Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth models_t5_umt5-xxl-enc-bf16.pth config.json google/umt5-xxl/special_tokens_map.json google/umt5-xxl/spiece.model google/umt5-xxl/tokenizer.json google/umt5-xxl/tokenizer_config.json --local-dir $P/wan
dl TianxingChen/RoboTwin2.0 embodiments.zip objects.zip background_texture.zip --repo-type dataset --local-dir $P/z
cd $P/RoboTwin/assets && for f in embodiments objects background_texture; do [ -d $f ] && continue; python3 -m zipfile -e $P/z/$f.zip . && echo "UNZIP_OK $f" || echo "UNZIP_FAIL $f"; done
cd $P/RoboTwin && python3 script/update_embodiment_config_path.py < /dev/null | tail -1
echo FETCH_DONE
