# Clean thesis provenance

## Source baselines

- Clean thesis branch: `thesis/windows-cuda-psro-clean-v0.1`
- Source thesis branch at cleanup: `thesis/windows-cuda-psro-v0.2` @ `51bed88313193a7bea976298fd1b97d7002a502e`
- Code/experiment branch: `research/windows-cuda-psro-v0.2`
- Formal experiment/figure baseline used here: `ed38cab490c18889af710afe52dec70768c5f4ce`

This branch is a working-tree cleanup only. It does not alter any experiment, numerical result, figure content, formula, citation key, or thesis claim. Historical material remains recoverable from the source thesis branch and Git history.

## Active thesis content

`main.tex` compiles only the following active chapters:

1. `chapter1.tex`
2. `chapter2.tex`
3. `chapter3_reward_aligned.tex`
4. `chapter4_reward_aligned.tex`
5. `chapter5_reward_aligned.tex`
6. `chapter6_reward_aligned.tex`
7. `chapter7_single_radar_game.tex`
8. `chapter8_reward_aligned.tex`

The active front matter uses only the reward-aligned Chinese/English abstracts, declaration, and symbols file.

## Active formal figures

All experiment figures below are copied byte-for-byte from `research/windows-cuda-psro-v0.2/local_runs/figures/` and are stored as PDF for LaTeX inclusion:

- `windows_cuda_time_q_training_return.pdf`
- `windows_cuda_time_q_validation.pdf`
- `windows_cuda_mdp_deep_training_return.pdf`
- `windows_cuda_mdp_validation.pdf`
- `windows_cuda_mdp_final_return.pdf`
- `windows_cuda_pomdp_deep_training_return.pdf`
- `windows_cuda_pomdp_validation.pdf`
- `windows_cuda_pomdp_final_return.pdf`
- `windows_cuda_mdp_hybrid_training_return.pdf`
- `windows_cuda_pomdp_hybrid_training_return.pdf`
- `windows_cuda_qmix_training_return.pdf`
- `windows_cuda_mappo_training_optimization.pdf`
- `windows_cuda_dual_validation.pdf`
- `windows_cuda_dual_final_return.pdf`
- `windows_cuda_dual_final_success.pdf`
- `windows_cuda_selfplay_checkpoint_selection.pdf`
- `windows_cuda_selfplay_crossplay.pdf`
- `windows_cuda_psro_br_checkpoint_selection.pdf`
- `windows_cuda_psro_restricted_game_value.pdf`
- `windows_cuda_psro_final_crossplay.pdf`
- `windows_cuda_psro_final_closure.pdf`

The Self-Play and PSRO checkpoint-selection figures are selection summaries, not reconstructed full training curves. The frozen formal delivery contains selected checkpoint metadata but not every intermediate validation checkpoint sequence.

## Removed from the clean working tree

The clean branch intentionally omits inactive legacy chapter variants, old canonical/Game-Final-A figures, obsolete reward-aligned figure variants, historical thesis plotting scripts/tools, trigger files, data copies no longer consumed by `main.tex`, and old CI workflows. These removals are organizational only.
