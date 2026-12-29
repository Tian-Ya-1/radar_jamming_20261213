# Clean thesis provenance

## Source baselines

- Clean thesis branch: `thesis/windows-cuda-psro-clean-v0.1`
- Source thesis branch at cleanup: `thesis/windows-cuda-psro-v0.2` @ `51bed88313193a7bea976298fd1b97d7002a502e`
- Code/experiment branch: `research/windows-cuda-psro-v0.2`
- Formal experiment/figure baseline used here: `ed38cab490c18889af710afe52dec70768c5f4ce`

This branch is a working-tree cleanup only. It does not alter any experiment, numerical result, figure content, formula, citation key, or thesis claim. Historical material remains recoverable from the source thesis branch and Git history.

## Active thesis content

`main.tex` compiles the following 13 chapters:

1. `chapter1.tex`
2. `chapter2.tex`
3. `chapter3_reward_aligned.tex`
4. `chapter4_reward_aligned.tex`
5. `chapter5_reward_aligned.tex`
6. `chapter6_reward_aligned.tex`
7. `chapter7_single_radar_game.tex`
8. `chapter8_dual_radar_game.tex`
9. `chapter9_team_radar_game.tex`
10. `chapter10_general_sum_game.tex`
11. `chapter11_posg_game.tex`
12. `chapter12_stackelberg_game.tex`
13. `chapter13_conclusion.tex`

The active front matter includes the declaration, reward-aligned Chinese and English abstracts, and symbols file. The back matter includes the achievements and acknowledgements files.

## Windows/CUDA formal figures for Chapters 4--7

All experiment figures below are copied byte-for-byte from `research/windows-cuda-psro-v0.2/local_runs/figures/` and are stored as PDF for LaTeX inclusion:

- `windows_cuda_mdp_deep_training_return.pdf`
- `windows_cuda_mdp_validation.pdf`
- `windows_cuda_mdp_hybrid_validation_return.png`
- `windows_cuda_pomdp_deep_training_return.pdf`
- `windows_cuda_pomdp_validation.pdf`
- `windows_cuda_pomdp_hybrid_validation_return.png`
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
- `windows_cuda_psro_robustness_and_actions.pdf`
- `windows_cuda_psro_final_crossplay.pdf`
- `windows_cuda_psro_final_closure.pdf`

Additional figures for Chapters 8--12 are maintained alongside their chapter sources under `thesis/figures/` and `thesis/markdown/figures/`. The Self-Play and PSRO checkpoint-selection figures are selection summaries, not reconstructed full training curves. The frozen formal delivery contains selected checkpoint metadata but not every intermediate validation checkpoint sequence.

## Removed from the clean working tree

The clean branch intentionally omits inactive legacy chapter variants, old canonical/Game-Final-A figures, obsolete reward-aligned figure variants, historical thesis plotting scripts/tools, trigger files, data copies no longer consumed by `main.tex`, and old CI workflows. These removals are organizational only.
