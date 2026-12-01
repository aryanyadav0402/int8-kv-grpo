"""The frozen files: every reading script, and the scripts staged on the cluster for v3, pinned by SHA-256.

Why: rules fixed before the data stay fixed (the repository's own rules). A reading in
notes/readings_*/ and a script staged for the cluster (phase2/) were fixed before their data existed, and the
staged ones' hashes are recorded in the study's records. An edit to one must not land unnoticed, so
it fails `tests`. An intended change (a decision recorded with its reason) updates the pin
in the same change.

The values were taken on 21 Nov 2026. Standard library only.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PINS = {
    # Added on 21 Nov: files that a reading imports or that produced a paper number.
    "notes/readings_2026-11-21_grader/math_reward_verl_6093e007.py": "085eb67055c6976fea529d5ed9c8f0c63a989e85295d532db0d41fde8db50974",
    "notes/readings_2026-11-21_v11/speed_gain.py": "c263b07c9b299fab39fe3cd16b7a3810af23e36f4144154ab3c14a314c4bbdba",
    "notes/readings_v2/tier2_saved_data_checks.py": "c4a308f8b166f2878c0a7c2286f34e8246d0eee4603cbced4f6841069b1bc691",
    # Every notes/readings_*/read_*.py and check_*.py.
    "notes/readings_2026-10-09/read_cores.py": "9aa09a5dd71a7af0e2f4863d7bc57a50926a51873bb204217256af1613927735",
    "notes/readings_2026-10-09/read_mismatch.py": "33edff8bffceb2f8d3149b29dfd6ad9a93b5248c6fa9282ec8f36d859d6111af",
    "notes/readings_2026-10-09/read_speed.py": "6ee1f9987a68fd300042bff27f8de3442ac18676c72a57369245244d9ad3dfc6",
    "notes/readings_2026-10-11_tk26/read_pilot.py": "52b6eab5ccea2b1275552e800fdd56b7f9533079548c4e1fa612bfcd7cc71746",
    "notes/readings_2026-10-12_c0/read_c0_evals.py": "fdec66766d85c8c351d64dc3a14ea1f155a541773beeac364b32f360ea4333c7",
    "notes/readings_2026-10-12_c1a/read_c1a.py": "573978316324da50fadfbbee22450770b538073ab77a2ff4eed12cee65ba0efb",
    "notes/readings_2026-10-13_c1b/read_b1_extra.py": "699fa40464fba499401c9ffc3f8d9aad67b46403c1ad0e418449c0a0b1a62449",
    "notes/readings_2026-10-13_c1b/read_review_8k.py": "682eda9e8f421a906fb5028087f40709f6272f533d34292a1d14578fe1903f1b",
    "notes/readings_2026-10-13_c1b/read_rollouts.py": "c114d0b0020583e0f936e328afa099e72d98f42ef4c235dd2089fbe7b74cec29",
    "notes/readings_2026-10-13_c1b/read_run.py": "9350473ff90670003112f31f6096ad660b2931bb2b2d57f39c034407d4df9954",
    "notes/readings_2026-10-13_c1b/read_tk44.py": "885ac836e422597ec6bbfd4e1cb2a10d51d9a4a19c0e53b55d370b164b0b4259",
    "notes/readings_2026-10-13_c1b/read_tk46.py": "29e4a02eb842bf571e75a448d7ea29257aa271775e4e58320594e04b1668fd41",
    "notes/readings_2026-10-13_c1b/read_tk48.py": "0f9b51079d33d2c000a3214f07e1df7a1fcd5d8fcf485806f945f966ca77f3d2",
    "notes/readings_2026-10-13_c1b/read_tk49.py": "b2fb7fba611cf70d7a7e245f80b1ba63715e40e6a8c4fd6de88ba9af901fb39a",
    "notes/readings_2026-10-13_c1b/read_tk50.py": "00d0476f3b392e6f901d70acf10607adad05dc1665ac12c867f365608d8b58bc",
    "notes/readings_2026-10-13_c1b/read_tk51.py": "ddffdf40f5e0078608d1407bd7d8ed09bc6996c5b9b8fd6490f31c12d6f76a5f",
    "notes/readings_2026-11-21_grader/read_gain_welch_raw.py": "4619242b25c8195a4c3e308eaccbab6d36b9d8cc2be08d02e6e29e942d761c37",
    "notes/readings_2026-11-21_grader/read_grader.py": "1129c97cd3aff718b5e67ab3fde7f1bfb97feedb5065ef17b2831145e0f0ab6f",
    "notes/readings_2026-11-21_grader/read_grader_verdicts.py": "9c1254735428e226b326479e72eb85cb41a95fca822fb24f7b0d3730f0563497",
    "notes/readings_2026-11-21_v11/read_first_token_share.py": "bad76ece28006aafca8cb38ced40ec8aef085d7f5ef1212b6b6e0242347f85d5",
    "notes/readings_v2/check_tk54_gates.py": "ae76f330e8f1f830b5de047f427dd89791c795e8dbc6a9b47adfcc394c5b4291",
    "notes/readings_v2/read_tk51_deep.py": "ba8b4c31fa73ff34266518389dde3dafce3d56bb9bf0b0aeed320ce33a68ac7b",
    "notes/readings_v2/read_tk53.py": "0552c35bca0ad2b9122adf39e5158cb09198f4a86164e7e23bcbd03f93425d3e",
    "notes/readings_v2/read_tk54.py": "724fa9b73c985376b4ac1b68a59bf81b59946302505cdcb7d1218f284c45b46e",
    "notes/readings_v2/read_tk56.py": "b01ca08c218f059bb0fa3be25a3143ddad871b0d65ae79f6ded55f6bf8586d0f",
    "notes/readings_v2/read_d24_same_path.py": "51d7d1e54d499ad585cddf20bcc0e77640a8ffa4c381f210fb8948e860861a83",
    # v3's confirmatory reading, run once on 25 Nov 2026: the runner, and our recomputation written after it.
    "notes/readings_v2/run_tk56_reading.sh": "8f546606c4cdc9ffa0a1fdf751562f4225d8c195b39f8d87184541a2039e428e",
    "notes/readings_v2/verify_tk56_reading.py": "643a639b7a1fd5157557b66b1a2c10e420afc93c5dfc4ce83e18ffd16adaa736",
    # D24's same-path reading, run once on 26 Nov 2026: the runner and our point-value check (both written before
    # it ran), the comparison of the two, and the archive of the four descriptive scoring folders (written after).
    "notes/readings_v2/run_d24_reading.sh": "5a966af43767542ac8f44825db06777112f4a20b7bf94a4245ddf71b0d328722",
    "notes/readings_v2/verify_d24_reading.py": "b536bbbb340d3184397d66425c2fca868c0a4db01239337cf8f994aedf290da6",
    "notes/readings_v2/compare_d24_verify.py": "f9d6be1cfd13a6256ff6957ee5f051bd0a1f9ff601f7f514c30a9fe0edc6f7c8",
    "notes/readings_v2/archive_d24_desc.sh": "ad9b55524d76a3971b243b918840ee537f9392e6e418610eb6a14f069127e2ae",
    # Paper v1.3 (26 Nov 2026): the recomputation of D24's intervals, buckets and equal-prompt values; the post hoc ratio
    # for the replication's models; every number of Table 10 and of the new text, rounded once from the raw files.
    "notes/readings_v2/verify_d24_rest.py": "0a259e0363c32bc1026752599aee6e9711b916a70c5886c4352c0f9702ffb2d2",
    "notes/readings_v2/v3_text_ratios.py": "e8834b60a9816af6db55d61b538dde0e422471dbfac4f7c18f12afd6a368eb34",
    "notes/readings_v2/paper_d24_numbers.py": "7bdc87734b413e5f66ff0ca85303a39c44c9036d0a26973b00cb35ee6a06a67d",
    # Paper v1.4 (26 Nov 2026): the two new figures (alpha per final model; k2 on the fixed corpus), drawn from the
    # pinned readings' saved outputs and D24's archived scoring of the untrained model.
    "notes/readings_v2/make_figures_v14.py": "6084dbfddc664886b24d9776f1eca28734728ad193fae9ef75d6b05a098329da",
    # The paper's v1.2 sources for the replication (26 Nov 2026): descriptions, derived numbers and GPU-hours.
    "notes/readings_v2/describe_v3_probes.py": "f072e6677becd28092f8994d1d6fd9e920e77e93ab4b5485a0dd87b9b1616131",
    "notes/readings_v2/paper_v3_numbers.py": "182c1061d3d95995dfffa972fd23f827def3c6ea62c8208e8821e1e3c9258615",
    "notes/readings_v2/v3_gpu_hours.py": "fb68d58917279d828f1f31032f2829b07c9fc0903d49f8ac800b8329ee977679",
    "notes/readings_v2/mabs_contrasts_v3.py": "575f9bf45a95cebe0e5fb00ba229c089d5d590bd820aff29e8bde6b5c1caa3a0",
    "notes/readings_v2/verify_tk56_rest.py": "a160beaf6b5f0a1c9d3dd2307f2a07211640b9157defbc66eb77a00037ade773",
    "notes/readings_v2/ep_moves_v3.py": "65c9cbab78de873ce0f4e86c7d7db483549df1781ff18c3fd8d75d4b7c3ca3de",
    "notes/readings_v2/table8_precise_v3.py": "11a6422e326b0e8bede92526d55abde1bac6f09f48db619db37a2070a5890c0f",
    # The scripts staged for v3's training, follow-ups and scoring (TK-53 to TK-57).
    "phase2/score_fixed_text.py": "29754b2e07203eb1dbb561aba34081d00030e639669de668a967931884c8234f",
    "phase2/run_score_corpus.sh": "a0bbc7d43d9de449873bcc3a0a6bbcba52aa72080187b79cbc0b9929270a2676",
    "phase2/run_score_corpus_sidecar.sh": "ee0c6b345405b718f3e430cb55fb4f11c7852ef0d421d4709344223845441910",
    "phase2/sidecar_weights.py": "367ae5e11f8742f900be19217bcbf77144f8be0ad629d8177a2481bf6490ecb4",
    "phase2/submit_tk57_step4.sh": "ff8e4c58adc89edc1f694f6d904125846bccc2a4df49267e1ce12aed834a62b9",
    "phase2/run_v3_block.sh": "c788604aac723179fe59302cb7ba895e7aaabee84f9bb0f27bb0fefd0a402a8c",
    "phase2/copy_run_checkpoints_block.sh": "ae57d0ccac9c2b89663844980951c5684c4a3070cb425e48e0f2486a28436adc",
    "phase2/run_v3_followup.sh": "6923fcffe36faf6a9d4abaad2d0d002164c5fafbf7155a1eed6729b0d7ea49fe",
    "phase2/run_v3_listing.sh": "487f1a952343650eb4534ecc690e3d273c9e41ee41f8c7119c9ffd2bda3e0981",
    "phase2/think_direction_v3.py": "770460627e64c166fa64d8cc5feceb812851b199629495555413ed438001f3ce",
    "phase2/run_think_direction_v3.sh": "dc2159c7d61250d3ce8a768f017567eec5f1fd1cf77d95e52424441e3143151b",
    "phase2/run_arm.sh": "a3aa1ab325fe0dbe8769f119030e8d63f59d5943c3eba944c384bfedc39134e1",
    # Other staged files.
    "phase2/arms.yaml": "07d5a0f74b08dc11962771b3d26bf804329c855e8c6fe5b6306d4c5e2fa4d5c9",
    "phase2/tree_hash.py": "c59aef97dab755253a3f12b78592e296de357bb826c40a56c1ecc5322c66cdb9",
    "phase2/token_weights.py": "578a04dfb9f0b95a0bfdcd2eff248ab47eab46050022fe590b490e960703c5ad",
}


def sha256(rel):
    path = ROOT / rel
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"


def test_frozen_files_unchanged():
    changed = ["%s: pinned %s, now %s" % (rel, want, sha256(rel)) for rel, want in sorted(PINS.items())
               if sha256(rel) != want]
    assert not changed, ("frozen file(s) changed. An intended change needs a recorded decision and updates "
                         "the pin in the same change:\n" + "\n".join(changed))


def test_every_reading_script_is_pinned():
    found = {p.relative_to(ROOT).as_posix() for pattern in ("read_*.py", "check_*.py")
             for p in ROOT.glob("notes/readings_*/" + pattern)}
    new = ["%r: %r," % (rel, sha256(rel)) for rel in sorted(found - set(PINS))]
    assert not new, "pin the new reading script(s) in PINS:\n" + "\n".join(new)
