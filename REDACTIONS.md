# Redactions in this branch (2026-12-10)

Host names and home-directory paths were removed from the branch copies listed below. The originals on the lab machine are unchanged. The two sha256 columns give the file before this change (commit f45c0d7) and after it, so that an original can be matched to its copy here.

## Rules

- A: the name of the shared hosts, in text, comments, docstrings and strings, is written as "remote host" or "remote RTX 3060".
- B: the "host" field of device records, which held the lab machine's name, is written as "local".
- C: home-directory paths are written as `$DINO_WORK`. In Python files, the root folder is now read from the `DINO_WORK` environment variable (default `<ROOT>`).
- D: the work folder on the remote hosts is written as `<remote_root>`.
- H: a recorded sha256 was updated because the file it names changed.

## Files left unchanged

- `ptc_cloth/work/outside_refs/index.json` and `ptc_cloth/work/outside_refs/mid4_actions.json` still hold home-directory paths, and `index.json` the machine name. Training runs record the sha256 of these two files and compare it with the reference runs, so changing them would make new runs fail that check.
- `ptc_cloth/work/runs/cloth_size/slim/cloth_sim_slim.pt` holds a home-directory path inside its saved config. Saving it again would change the checkpoint.
- Paths under `/data` are left as they are.

## Hash records

The `SHA256SUMS*` lists record the files as they were run, so for an edited file they do not match the copy here. The exception is `ptc_cloth/work/results/ptc_split/SHA256SUMS_v4`, which was updated because `run_pm_r2.sh` checks it. The reference configs in `outside_refs` keep the sha256 of `lh_common.py` as it was run. The start check of an outside run allows that field to differ.

## Changed files

| file | sha256 before | sha256 after | rule |
|---|---|---|---|
| `ptc_cloth/README.md` | `2942c673e1f6fbda40f15db84999583fb33a7672542ed33e219d96ae07acce5a` | `dab65b23e52a242de1beff55249c403169d72b2c2d28a8239c83ae46dc39ff0b` | C |
| `ptc_cloth/analysis/pusht_planning_ptc/reading_pp.md` | `e2a06421cf7c9c72a93cc36a31dc1855c7be2834bab3560a6fab2e856a20192e` | `f35f486f8fa5a992b2bfdd116b1082517b4ec25cd81dc9f7cb1e8c9f3ff6a266` | A |
| `ptc_cloth/docs/20261206_pusht_planning_ptc/design.md` | `02dc225192689c87e35058ed5660f90bbe6f40fd70aafc1acfc95892345b3756` | `97a8c88896e78e5e35947057b456110eb33cc4cb7f132cdfb8b2946f83eaa5ce` | A |
| `ptc_cloth/docs/20261206_pusht_planning_ptc/result.md` | `53211280442d5ec1af0f0da86bc952a435017d69e62694382a2246410812192d` | `1e1eef76c800603f7777e9c8d1cd65a7e91ba5e054fa0ff1dfd595de58ce84e7` | A |
| `ptc_cloth/docs/20261208_ldr_dinov2/design.md` | `357549d49e344891a07a83db6202a1222cfe91480d06bb923a9d75c4e1ce4387` | `416bf6b69dae6c7e24fcb644c813699ab87994b5fc3390c65966682ca93316d0` | A |
| `ptc_cloth/docs/20261208_long_rollout/design.md` | `52cd957c0ca66a3220e4f400d62b5327e3d46fced62e4c2539aa0697d26f5d36` | `faae79406de49af9cd9ad2360a6b510d33ecb5f0456a524b1783525d492fa2b9` | A |
| `ptc_cloth/docs/20261208_ptc_mechanism/design.md` | `e3f194092d3f4a86a955c20add8d7a13c2f2aedb271d37d4246611d5a95681c6` | `b7caed32b23b2338372f6b01016978434a81ab60416d77ed7dfd22eaeb5b5483` | A |
| `ptc_cloth/docs/20261208_ptc_other_datasets/design.md` | `c52afe92470897aa561661a574ce192577662cd45c7456868964c08c663d2795` | `a96f3101baecaf0929f3c2d3fcfede66a818a6df13a2224f02030bf723f8a28a` | A |
| `ptc_cloth/docs/20261208_ptc_other_datasets/result.md` | `d848209869a6cb0a08344432558335855b7fb3b3d81e2309cd2ba5b29863602b` | `7dbbe0b748a0d56c81e79def24ab1efd129b32cffa1c02f6b5f7dde49f364216` | A |
| `ptc_cloth/docs/20261208_ptc_pview/design.md` | `29b36b9ce8132f2071a873d5ca674859d675e14fcf095c6bd673ce5f5b5afb0a` | `bc814f55d184de3fefcfb3651726aa23f9edad52839c095dad5c697062e77150` | A |
| `ptc_cloth/docs/20261209_sand_acwm_match/design.md` | `c2efded3a1bc89457f30744378bd336f4bd2daa6dd329569a44fae7d73607817` | `47f5ba37b4b8cd5893e5a5a21dd6db6ea1f188ca27098c7af9a9b0393f575baa` | A |
| `ptc_cloth/docs/20261209_water_acwm_match/design.md` | `c8c24f50bc81fe599a39735eaada803ed84ffde9f67f78329c81628647b9c809` | `6823c203d449a7d23c94ed6d2be4f0ea72a54b2d6d522f1c73e6c4930fd3d1af` | A |
| `ptc_cloth/reports/lc6_patch_stage3/lc6p_values.json` | `a562c3e837e5cc4bc82c9286133649194013683447c8166b90471644da4d9076` | `a92953d736fc510a52d9a4e8a591abafb255a147dbaa892a43e92b502fcccb1b` | B |
| `ptc_cloth/work/outside_refs/inputs.json` | `7274f95c0b5c26fdfbd08ef3327057606ba8e43073de6659cabab946bb5814ff` | `3b41a3241ffc69b3becfd91ce9aa101cc4de166d3cbfac54ab166ef20af6b6bc` | H |
| `ptc_cloth/work/outside_refs/token_stats.npz.json` | `0960c49edb67d1c7152376ea0604ee92829e8fda3826f0e6dc085d9f86af4695` | `34a5d400b9b4c9a41b048fe47df03bba03d8641be55839f79784501f8f8d1e5b` | C |
| `ptc_cloth/work/results/lab/fixed_token/ft_common.py` | `0fb6ebadabe8a5fbb3015564a1a91803502dc4f98c26dc5548d5458d5138def7` | `a07bb15f9d2e218882b432fe8cbc714197c26cd390692329fc70aff2788d6cee` | A, D |
| `ptc_cloth/work/results/lab/size_law/analyze_n3.py` | `06ab2a5713f52eec62791d8b060960a26ff4fef47dc48f08a621693e6538594f` | `743ef67dc9cdd8462a1d999472546f53b52998178fd33347507cfdc90b019c21` | C |
| `ptc_cloth/work/results/lab/size_law/large_42/analyze_large42.py` | `50b045f61595d1b33e32b8152790f75cd2c4ea7a5cc0909f13d94ed0a96e0830` | `4a6bf4dcde3b37bab7a89bc72fdfc4a612522b6f3a39f6d04bfe364b6ff2200a` | A |
| `ptc_cloth/work/results/lab/size_law/large_42/ls_common.py` | `a4d3ad438d64a5290b5c13923a9e124c2754b7ff43a3353db4440e7a136929fa` | `6c6119721527a9afe293c414756896a4e34a90faf2fe48c7d240c0eb62b17fdd` | C |
| `ptc_cloth/work/results/lab/size_law/n4_extra.py` | `ad450cbf92f62529a9c79b7d7a1baad332426e135ef37db8e44f577d3ef60c0e` | `cf7465fe9b837db743be24a3cc52919c848e1a475cd643bf45eb10ed86dbdf00` | C |
| `ptc_cloth/work/results/lehami_cloth/lc_analyze.py` | `c91a8f0bc825352e1fe670e88776ce27ed845a404b7fbb4624ed9ba261a94ede` | `f5d38e3cae3d6bd9871121feff33577d04fafde7b1aa343bc9e476a0b4ab3ae0` | C |
| `ptc_cloth/work/results/lehami_cloth/lc_convert.py` | `b9eb8189a3285fd3e06535cec300e9ddf7bbb5b8d308afa24afd556d7f2ed330` | `551ced80789b6d0cbd771c817031f1b9e1206f131e6477770fe387c1ec4879b7` | C |
| `ptc_cloth/work/results/lehami_cloth/lc_eval.py` | `f9a916de8e49d0578c52ffe4c668b897afeafc8bd536d9e6dab873a8d9d2e8da` | `3bc84a22fe10758204c2eb0d943ac246cb284c9b12ec75cceef28ada66471d1c` | C |
| `ptc_cloth/work/results/lehami_cloth/lc_prep.py` | `3c77a1ae6fe81fe6cfe422ca7d7706a302c2173883105c7f98cf1360ce660528` | `c4cf83ebb7d3770b7879b673c699bae2657881151df88905857469a68b57836a` | C |
| `ptc_cloth/work/results/lehami_cloth/videos/make_cloth_videos.py` | `2b1dce0033aa14861a5740fd12e54a201d3311d80c3137f07f726782e04f39e7` | `d7a738ef8ccc2de8152705deed8dec02510ee092adc57f2f2391af4f48a7b45d` | C |
| `ptc_cloth/work/results/lehami_phyworld/lh_common.py` | `1f23258fb88bdfb1588eb5990895f28251bc4a5c27f5359c66b5b37e87679fc6` | `59a92434bb16091cc585f8b8b6ab92053ccc8abb5e152f74694206486bc8b2bb` | C |
| `ptc_cloth/work/results/long_rollout/README_gen_long.md` | `dd9a49a48152267cd39e87b12b5ec0d709b61e670aa26b941a1203438c8e66a2` | `53803725bbb6dda2472071ef6f6bd5c76c066ab233e49ccd4c106c69eb5b144b` | A |
| `ptc_cloth/work/results/ptc_other/README_run_with_stubs.md` | `0a2c1331c5bee7851861138d2130343e51b1d8e6199470473a3575707c6198ce` | `025ef9beb1a1180d45597302bb472fa56ea361d03fe4ff989f60428502b93d6e` | A |
| `ptc_cloth/work/results/ptc_other/run_with_stubs.py` | `02f38425400eb89fe5883c20cc5fb676d7bf9b619ecdea56712b45d0708afc72` | `57955d3f045e1af1a5a87483671bdd4f24d7201e1e91cc0b635c9676bf967b30` | A |
| `ptc_cloth/work/results/ptc_other/tests/test_po_pw.py` | `ee306ad3ca6756e7dbafef17976f57269f45ebd91fdca3c8020355d8b11f41f4` | `51305cbf2d119f5e7b7fad33f4ef688f97e342525d25434812d149ea77426958` | A |
| `ptc_cloth/work/results/ptc_other/tests/test_run_with_stubs.py` | `fdfa12b8e56a65465c89b46b5a5e6269a92a7047165a250c95de5548de05d01c` | `c7f7c855da4ea24b90f0fa4793abccda594cd8dfb61fd7a86d2a8aa182af6dcd` | A |
| `ptc_cloth/work/results/ptc_split/README_v4.md` | `a9f41541d298abcdb2448a908bc251dce67b37a42877622aa1f5ff075693b0c1` | `b1d0eff80bdba4cd6d5489d5dec4d8f7b176d49b718a32994d2be84bf4b97b31` | C |
| `ptc_cloth/work/results/ptc_split/SHA256SUMS_v4` | `971f56c81c04b0becbb1659b24d16380c0c83c100b8e832d2e75a04e752a7b69` | `1bf4bc91d7e748aad5bd8118550c6220dd82d1f508807b5bd38ac5ff5af78454` | H |
| `ptc_cloth/work/results/pusht_planning_ptc/README_pp_eval_v2.md` | `1257c473fe17e452566987504b9c126abf105f50b8980a382bd52db928755a2a` | `7200e5eb8879e3e7f40ca19a657299e38c3fedfd6b65118f97e6b95e3f0e15e6` | A |
| `ptc_cloth/work/results/pusht_planning_ptc/pp_vhost.py` | `75729b9faf066a75cac1b30040d060163be7056de074c714eb3f3e2f2afbde42` | `8464a1975b8b52aea17eab0f3c6de2b8fb07369e34b7cf42a4e831b2dfed6606` | A |
| `ptc_cloth/work/results/pusht_planning_ptc/run_pp_eval_v2.sh` | `7635bd6e986dd6bec227faa9a5cdbc033823c8bc708aa80345520eeece02c244` | `7ce874a16daf6e85a84da7c490f9453f04fd406eb5dd4a568208e8468dc79cae` | A |
| `ptc_cloth/work/results/pusht_planning_ptc/run_pp_eval_v3.sh` | `45dd0ecd0f1dc810c088bc0b5378d88322b006e7569aeb4b43e71f8ff337f841` | `3098e420c43ff3ba0c8af70c358cb1038c546330bdd60edb96c42c6ef6007933` | A |
| `ptc_cloth/work/results/pusht_planning_ptc/run_pp_eval_v4.sh` | `7f69aa5e1c3c110aa4da7f7072af0149d4d47b1c909ff0d4d47c3e910abe747a` | `f4765609c2b198a9408d9a3059640b1cd111902f9513d0f2c20c8df0b90bfee6` | A |
| `ptc_cloth/work/results/uwm_jepa_phyworld/common.py` | `e73ac447a402884f6a44d1e0e4219ee446cdbf908e3d3ce1073cf6d33dd95b66` | `2f085a9d6e41b97479f9458a5f8495e37306b67125db56fe4337bacf07131660` | C |

## sand_acwm_match files (2026-12-11)

These copies were redacted when they were added. Here "sha256 before" is the original on the lab machine, which is unchanged. In addition to rule A, host names with a number are written as host0 to host5, the lab machine's name in a device record is written as "local" (rule B), and:

- E: quoted requests are written as "(사용자 요청)".

In `rounds_cands.json` the folder names in the paths changed with the host names, so they do not match the folders on the lab machine.

| file | sha256 before | sha256 after | rule |
|---|---|---|---|
| `ptc_cloth/docs/20261209_sand_acwm_match/result.md` | `31490476c992d4050131066f3b3aca79786bf4889fbdff410ae910ce79976e6d` | `670bf9c763b03ae2580dcf9c732ede1886f5b1e4166603cbfec230f663c39afa` | A |
| `ptc_cloth/docs/20261209_sand_acwm_match/design.md` | `d686cf66fb45b3502d20b6b06798b4870121ba3de63227efe9d14114ae927f86` | `166d102a440e52d017d1cad0577f2d7f4c9ccec8c6b5ce87941b852ef143dbf7` | A, E |
| `ptc_cloth/analysis/sand_acwm_match/result_rounds1_2_analyst.md` | `118984b43525c0bf2c202a262a388766afeb4195d09c87a2ee1e818efc945edc` | `cc59a1ff7dbba3f6c7714355cdc8458ff81ca05e53ff7aab42e63ed361504147` | A |
| `ptc_cloth/analysis/sand_acwm_match/rounds_cands.json` | `fe1d59b2310a2a4779119e61923c6c1d71d2aad784482ad903f1f8962b6065d1` | `227baac42486a8373028019bf817d200a0e2b376a278b6fbe8134634da4fcd2f` | A |
