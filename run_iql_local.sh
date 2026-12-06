#!/bin/bash
# ==============================================================================
# IQL + shared exploration memory, local. 6 runs: 3 maps x 2 arms, seed 1.
#
#   baseline      no sm_* flags at all -- unmodified IQL
#   chosenfeat    mechanism hashing the verified enemy block
#
# All-features is deliberately omitted. The feature-selection hypothesis (enemy
# block versus whole observation) is already tested by the QMIX campaign; IQL is
# a secondary algorithm answering the narrower question of whether the mechanism
# beats an independent learner. The baseline is NOT optional -- without it the
# mechanism numbers mean nothing, and QMIX's baseline cannot be borrowed because
# IQL has no mixer.
#
# WHY IQL
#
# The task description names the comparison as coordinated shared-memory
# exploration "compared to independent active learning". IQL is literally that:
# no mixer, no centralised critic, so the shared memory is the only coordination
# present. It also reuses q_learner, the learner that works.
#
# CONFIG
#
#   standardise_rewards=False   EPyMARL enables it by default; PyMARL, behind the
#                               published figures, has no such option. SMAC
#                               rewards are strictly non-negative, so subtracting
#                               a running mean manufactures penalties and the
#                               agent learns to die quickly. Verified in cluster
#                               job 377: with it ON, 0.0000 enemies killed and
#                               35-step episodes; OFF, 0.4437 and 64.5.
#   use_rnn                     already True in iql.yaml
#
# iql.yaml is otherwise left at its defaults: epsilon_anneal_time 200000 (QMIX
# uses 50000), lr 3e-4, hidden_dim 128, mixer None. Each algorithm should use its
# own published configuration rather than being matched to the other -- but note
# IQL therefore explores via epsilon four times longer than QMIX, which matters
# when comparing how much the mechanism adds.
#
# PUBLISHED IQL COMPARATORS (SMAC Table 2, test win rate %)
#   5m_vs_6m  49      3s_vs_5z  45      3m  not listed
# Check the baseline arms against 49 and 45 before reading the mechanism arms.
#
# COST: measured 91 steps/s at 6 concurrent on 16 cores (1.476M steps in 4h30).
# At 10.05M that is ~30 h per run; all 6 fit in one wave, so ~30-32 h total.
# 3m at 4.05M finishes much sooner and frees cores for the rest.
#
# Usage:
#   ./run_iql_local.sh              all 6 runs
#   STEPS_HARD=2000000 ./run_iql_local.sh    shorter, for a sanity pass
# ==============================================================================
set -u

export SC2PATH=/home/masterjet/StarCraftII
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY=/home/masterjet/miniconda3/envs/marl/bin/python
EP=/home/masterjet/Projects/epymarl
LOGS=$EP/train_logs/iql_single_seed
STEPS_HARD=${STEPS_HARD:-10050000}
STEPS_3M=${STEPS_3M:-4050000}
MAXPAR=${MAXPAR:-6}

mkdir -p "$LOGS"
cd "$EP" || exit 1

# arm | map | obs_slice | steps | test_interval
RUNS=(
  "baseline    3m        -      ${STEPS_3M}    20000"
  "chosenfeat  3m        4:19   ${STEPS_3M}    20000"
  "baseline    5m_vs_6m  -      ${STEPS_HARD}  50000"
  "chosenfeat  5m_vs_6m  4:34   ${STEPS_HARD}  50000"
  "baseline    3s_vs_5z  -      ${STEPS_HARD}  50000"
  "chosenfeat  3s_vs_5z  4:34   ${STEPS_HARD}  50000"
)

echo "[iql] $(date)  ${#RUNS[@]} runs, up to ${MAXPAR} concurrent"
for r in "${RUNS[@]}"; do
    # shellcheck disable=SC2086
    set -- $r
    arm=$1; map=$2; slice=$3; steps=$4; tint=$5
    tag="${map}_${arm}_s1"

    mech=()
    if [ "$arm" != "baseline" ]; then
        mech=(sm_active_selection=True sm_count_mode=per_agent sm_combine=minimum
              "sm_obs_slice=${slice}" sm_select_beta=0.1 sm_hash_dim=16
              "sm_beta_anneal_time=${steps}" sm_bonus_scaling=relative)
    fi

    while [ "$(jobs -rp | wc -l)" -ge "$MAXPAR" ]; do sleep 30; done
    echo "[launch] ${tag}  steps=${steps}  slice=${slice}"
    nohup "$PY" src/main.py --config=iql --env-config=sc2 \
        with "env_args.map_name=${map}" \
             "t_max=${steps}" \
             test_nepisode=32 \
             "test_interval=${tint}" \
             use_cuda=False \
             use_rnn=True \
             standardise_rewards=False \
             save_model=True \
             save_model_interval=2000000 \
             "local_results_path=${EP}/results/iql_single_seed/${tag}" \
             seed=1 \
             "${mech[@]}" > "$LOGS/${tag}.log" 2>&1 &
    sleep 15
done

wait
echo "[iql] all runs finished  $(date)"
