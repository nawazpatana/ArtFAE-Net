# data/processed: tables built from the raw data (not in git)

| Path | Contents | Before 2026-12-09 |
|---|---|---|
| `artemis_balanced/{train,val,test}.csv` | the cleaned and balanced splits used in the paper | `data/artemis_balanced/` |
| `artemis_balanced_30k/`, `artemis_balanced_locked20k/` | earlier variants of the splits | `data/artemis_balanced_30k/`, `data/artemis_balanced_locked20k/` |
| `paper14k/train.csv`, `paper_split/` | the conference-paper split | `data/paper14k/`, `data/paper_split/` |
| `clean_artemis/` (`images` is a symlink to `../../raw/wikiart/images`) | the image folder named in the splits | `clean_artemis/` |
| `artworks_20k.csv`, `{train,val,test}_artworks.csv`, `selected_human_annotations.csv`, ... | the artwork lists and annotations of the 20k selection | the top of `data/` |

The splits keep the image paths they were written with (`clean_artemis/images/<file>.jpg`, relative to the
repository root); they are hashed in the frozen records, so they are not rewritten. Open them with
`ROOT / artfae_balance.paths.moved(image_path)`, or run pinned code in the old-layout view.
