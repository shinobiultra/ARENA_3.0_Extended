## 13.2 — Denoising-Time Causal Patching

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.2-B1 | Table's "mean over steps 2-19" averages latent over 2–19 but controls over 3,5,…,19; unpaired | CONFIRMED | P13.2:1059 ODD_STEPS=1,3,…,19; :1095 vs :1098 both `mean[1:]` under one heading; :1129 "beats random by 0.07/0.31" compares different steps | C |
| 13.2-B2 | Q2 says recovery measured inside patched region; CLIP margin scores whole image | CONFIRMED | Reveal P13.2:1533 "measured in the region we patch"; `part2_…/utils.py:476-478` `clip_donor_margins` on full decoded images | T |
| 13.2-B3 | Both latent-patch exercise definitions commented out, test calls fail | ALREADY FIXED | P13.2:793-802 stubs with bare `#` lines (the fixed '# EXERCISE' bug class) | — |
| 13.2-B4 | Docs promise call-entry latents but patch applied after storing state; resumed runs keep full timestep list | CONFIRMED | P13.2:925 "latents[i] entering call i"; :982-995 patch after `states` stored; `first_step=k` makes latents[0]=step k while timesteps lists all; utils only reads `latents[-1]` | T |
| 13.2-L1 | Toy "latent" patch hooks denoiser input, DDIM keeps recipient x; SD overwrites state | CONFIRMED | `part2_…/utils.py:225` latent site is input pass-through; P13.2:355 eps uses own `x`; SD P:982-984 replaces `latents` | D |
| 13.2-L2 | Opener supplies both headline answers; mid-block prediction comes after its curve and explanation | CONFIRMED | P13.2:15-20 gives 0.12/0.45/0.64 and toy last-call before predictions (:508, :1049); mid prediction :1135 after answer at :1126 | T |
| 13.2-L3 | Four random channels recover 0.705 vs 0.813 planted; overlap unreported | CONFIRMED | `randperm(12, seed 0)[:4]` = [8,0,5,9], contains planted channel 0; P13.2:549 expects others "recover nothing"; output :570 | D |
| 13.2-L4 | Play cell shows only donor and recipient, not the patched image | CONFIRMED | P13.2:1171-1182 plots `("donor","recipient")` only; output 0.02 CLIP vs 0.83 pixel recovery | C |
| 13.2-L5 | Random patch uses donor channel statistics, may carry colour | CONFIRMED (facts) | P13.2:817-822 noise × donor masked std + donor mean; "only damages" (:1127) is the judgment part | D |

## 13.3 — Concept Directions and Diffusion LoRA

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.3-B1 | Editing both guidance halves equally does not cancel; net shift δ remains | CONFIRMED | P13.3:302 "would cancel in the guidance sum"; u+s(c−u) with both +δ gives +δ (only the guidance term cancels) | T |
| 13.3-B2 | Shuffled-label direction claimed norm-matched but not normalised | CONFIRMED | P13.3:408 "three directions at the same norm"; :429 raw `hspace_direction`; only `random_direction_like` rescales (`solutions.py:107-110`) | C |
| 13.3-B3 | Five exercise cells commented out, active test calls follow | ALREADY FIXED | P13.3:205-213, 262-270, 339-357, 698-704, 925-933: bare-`#` stub class | — |
| 13.3-L1 | Colour mask is diff of two independent same-seed scenes; barn geometry changes | CONFIRMED | P13.3:171 mask = differing pixels; `media/hspace_colour.png`: blue and red barns differ in shape and layout | D |
| 13.3-L2 | h-space failure doesn't establish cross-attention decides colour | CONFIRMED | Summary P13.3:524 asserts it; no cross-attention intervention in the lesson | T |
| 13.3-L3 | Rank-one conclusion rests on mean margin over six pictures | CONFIRMED (facts) | Variant table P13.3:1075-1090 prints means only; per-picture margins printed for full slider only | D |
| 13.3-L4 | Dog erasure is 4-way forced choice; 3 of 12 dogs still classified dog | CONFIRMED | Detection = argmax over dog/cat/car/park; output "dog 1.00 → 0.25" = 3/12 | T |
| 13.3-L5 | Q3 example `C < B = A` equals key `C < A = B` | CONFIRMED | P13.3:1489, :1544 example; key :1565; ties are unordered, so scorer gives full marks | T |
