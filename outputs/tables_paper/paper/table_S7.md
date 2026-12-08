# Table S7. Metadata labels against the mixture partition

| unit | mixture fitted on | K | best labels, small cells merged | ARI, small cells merged | best labels, small cells dropped | ARI, small cells dropped | actors dropped | bot flag | bot flag plus two automation accounts | core role | activity tier | review-heavy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pytorch | all actors | 2 | login bot flag | 0.544 | platform bot label x core role | 0.005 | 3 | 0.54 | 0.54 | 0.00 | 0.00 | 0.00 |
| pytorch | all actors | 3 | login bot flag | 0.593 | activity tier x review-heavy | 0.004 | 0 | 0.59 | 0.59 | -0.01 | 0.00 | 0.00 |
| pytorch | without bot accounts | 3 |  |  |  |  |  | n/a | n/a | 0.04 | 0.00 | 0.00 |
| home-assistant | all actors | 3 | platform bot label | 0.313 | review-heavy | 0.012 | 0 | 0.29 | 0.29 | -0.03 | 0.01 | 0.01 |
| home-assistant | all actors | 4 | platform bot label x core role | 0.438 | platform bot label x core role | 0.392 | 3 | 0.19 | 0.19 | 0.37 | -0.01 | -0.01 |
| home-assistant | without bot accounts | 2 |  |  |  |  |  | n/a | n/a | 0.40 | 0.00 | -0.01 |
| home-assistant | without bot accounts | 3 |  |  |  |  |  | n/a | n/a | 0.39 | 0.00 | -0.01 |
| home-assistant | without bot accounts | 4 |  |  |  |  |  | n/a | n/a | 0.44 | 0.00 | -0.02 |
| rust | all actors | 2 | login bot flag | 0.198 | core role | 0.074 | 0 | 0.20 | 0.37 | 0.07 | 0.00 | 0.00 |
| rust | all actors | 3 | login bot flag x core role | 0.081 | core role | 0.074 | 0 | 0.03 | 0.07 | 0.07 | 0.06 | 0.02 |
| rust | all actors | 4 | login bot flag x core role | 0.056 | core role | 0.050 | 0 | 0.03 | 0.05 | 0.05 | 0.02 | 0.03 |
| rust | without bot accounts | 2 |  |  |  |  |  | n/a | n/a | 0.06 | 0.09 | 0.01 |
| all four projects | all actors | 2 | login bot flag | 0.292 | login bot flag | 0.292 | 0 | 0.29 | 0.35 | 0.03 | -0.01 | 0.00 |
| all four projects | all actors | 4 | login bot flag x core role | 0.141 | login bot flag x core role | 0.127 | 5 | 0.08 | 0.10 | 0.11 | 0.05 | 0.02 |
| all four projects | without bot accounts | 4 |  |  |  |  |  | n/a | n/a | 0.13 | 0.04 | 0.02 |

Note. Adjusted Rand index (ARI; agreement between two partitions of the actors, 1 = identical, 0 = chance) between the mixture's partition and partitions built from metadata labels, for each class count K that passes the stability rule. Columns 4 to 8: the label or cross-tabulation of labels with the highest ARI among all subsets of the five labels, under two rules for cells with fewer than 10 actors. 'Small cells merged': those cells are pooled into one cell. 'Small cells dropped': their actors are left out of the comparison. Reporting both rules was decided after seeing results. In pytorch the two rules differ sharply because the best label is the bot flag and its bot cell holds 6 accounts. The last five columns are the ARI of each single label, all cells kept. Rows 'without bot accounts' use the mixture refitted without bot accounts (added after seeing results); the cross-tabulation search was not run for those fits, and the bot flags do not vary (n/a). Classes are summaries of the fitted mixture.

Sources: outputs/round_b/full/tables/meta_crosstab_best.csv (rank 1, stable K; rules ari_merge_small and ari_drop_small; columns subset, ari, actors_in_small); bots_and_partitions_ari.csv (versions primary and nobots, stable K; partitions any_bot, any_bot_ext, core, activity_tier, effort_high).
