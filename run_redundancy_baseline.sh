#!/usr/bin/env bash
# Instrumented baselines for the redundancy measure.
#
# The redundancy ratio is undefined for the published baseline because that arm
# keeps no count tables. These runs keep the tables while behaving exactly as
# the baseline: sm_active_selection=True makes the controller record every
# (obs, action) pair, and sm_select_beta=0 makes the bonus it computes exactly
# zero, because the bonus is multiplied by beta before being added to the
# acting values. The argmax is therefore the baseline's.
#
# Budget is 1.05M steps, not the full 10M, because redundancy is logged at every
# evaluation point, so the comparison is made at a matched step count against
# the curves already recorded in jobs 378 and 379. If the run is stopped early,
# whatever step count completed is still usable for the same reason.
set -u
cd ~/Projects/epymarl || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# a non-interactive shell does not read ~/.bashrc, so set this explicitly
export SC2PATH="$HOME/StarCraftII"
LOGS=~/Projects/epymarl/train_logs/redundancy_baseline
mkdir -p "$LOGS"
PY=~/miniconda3/envs/marl/bin/python
STEPS=1050000

launch() {   # map  slice  seed
  local map=$1 slice=$2 seed=$3
  local tag="${map}_baseinstr_${slice//:/-}_s${seed}"
  nohup "$PY" src/main.py --config=qmix --env-config=sc2 with \
      "env_args.map_name=${map}" "t_max=${STEPS}" \
      test_nepisode=32 test_interval=20000 \
      use_cuda=False use_rnn=True standardise_rewards=False \
      "seed=${seed}" \
      sm_active_selection=True sm_count_mode=per_agent sm_combine=minimum \
      "sm_obs_slice=${slice}" sm_select_beta=0 sm_hash_dim=16 \
      "sm_beta_anneal_time=${STEPS}" sm_bonus_scaling=relative \
      > "${LOGS}/${tag}.log" 2>&1 &
  echo "[launch] ${tag}"
}

echo "[redundancy] start $(date)  steps=${STEPS}  seed=1"
# One seed, all three scenarios, both projections. The mechanism side already has
# five seeds logged every 20k steps in jobs 378 and 379, so a single baseline run
# is judged against a measured distribution rather than against a point estimate.
launch 3m       all  1
launch 3m       4:19 1
launch 5m_vs_6m all  1
launch 5m_vs_6m 4:34 1
launch 3s_vs_5z all  1
launch 3s_vs_5z 4:34 1
echo "[redundancy] launched $(pgrep -fc 'main.py --config=qmix') runs"
