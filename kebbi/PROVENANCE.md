# Where this port came from

Copied on 21 Dec 2026 from `D:/medcare-kebbi` (the Kebbi Air version of 小慈), commit `b0d6a57b6f6e55681e5cc91a67b84fc20d6c00fa`
(`b0d6a57 小慈 on Kebbi: the app, the host program, her face and emotions`), **with its uncommitted 0.5.0 changes**,
so this copy is what the Kebbi Air runs today (`medcare-kebbi.apk` 0.5.0, built 15 Dec 2026 21:54), not the last commit.

## The uncommitted changes that came along

| File | Lines added | Lines removed | What |
| --- | ---: | ---: | --- |
| `README.md` | 13 | 0 | the section 'A server behind https links (15 Dec 2026)' |
| `android/AndroidManifest.xml` | 1 | 1 | version 0.4.0 -> 0.5.0 (versionCode 4 -> 5) |
| `android/src/tw/medcare/kebbi/Dashboard.java` | 22 | 14 | the dashboard can open MedCare at an https address (link.web) instead of the laptop's pages |
| `android/src/tw/medcare/kebbi/MainActivity.java` | 2 | 2 | VERSION 0.5.0; the dashboard button passes link.web |
| `install-kebbi.ps1` | 3 | 1 | the -Dashboard <https address | laptop> option, written to link.web |

Proof that the copy is the 0.5.0 app: `build.ps1` run on the copy before any change gave a `classes.dex` with
SHA-256 `c83ee93af006c0c97c28f4ecc2e7446a3631b75081fc890b5f3f059b3aee0745`, the same as the `classes.dex` inside
`D:/medcare-kebbi/medcare-kebbi.apk` and in `D:/medcare-kebbi/build/`. That APK is kept, outside git, as
`reference/medcare-kebbi-air-0.5.0.apk`.

## Left out on purpose

- Secrets: `home/.medcare_kebbi/link.key`, `home/.medcare_kebbi/settings.json` and `settings.json.bak-laptop-20261215`
  (both hold a robot key). The port makes its own link key (`python -m host --make-key`, done by `install-kebbi.ps1`),
  and a fresh `settings.json` without a robot key, pointing at this laptop's server (127.0.0.1:8001), was written by the first start here. The account is connected on the
  robot (README: Another account).
- Logs, which hold Tailscale addresses: `home/.medcare_kebbi/host.log`, `signin.log`, `tmp/**/*.log`.
- Rebuilt instead of copied: `venv/` (made again from `requirements.txt`), `build/`, `medcare-kebbi.apk`, `pipcache/`,
  `npmcache/`, `tmp/` (Chromium 88 and test leftovers), `.pytest_cache/`, `__pycache__/`, `.git/`,
  `home/.cache/huggingface/.agent_harnesses.json`.

## Her face and her emotions ("the old face files")

`design/face/source.png`, `design/face/originals.json` and `design/index.html` hold the user's own picture: they stay on
this machine, never uploaded. Every file below was checked byte for byte against `D:/medcare-kebbi` when it was copied.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `design/face/originals.json` | 109509 | `24b2bca392456f821f96e743f02d4a494a6171dece87761c4834c600d6876bc7` |
| `design/face/source.png` | 1068254 | `7110bfe32a38e2fe9989606363d5131701cc6865de56e4fe0ffcaac24ac05339` |
| `design/faces.json` | 4875 | `e9d331739a37d4153f2f26ba82fe29f38c1c40110853b396da3f9bdb61bdeee1` |
| `design/emotions.json` | 9708 | `e2b9b48f9195028b059dd54db9996aa1c4c6a26ff4fdee5641bbd1b48f162ff4` |

## Voice models (in `home/`, not in git)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `home/.medcare_reachy/models/stt/kws/decoder.onnx` | 759829 | `63a22dd60f40fff082ac3e09afa507f6787da36df76ded2fbe145fa233e22c21` |
| `home/.medcare_reachy/models/stt/kws/encoder.int8.onnx` | 4599656 | `408bbd740838c42d5bf6d1c5b80b3c88b616c7860b92d980328b5b068c76ae48` |
| `home/.medcare_reachy/models/stt/kws/joiner.int8.onnx` | 86629 | `190d4067b4cc20b72a42a1916e69d92052000fb7051a427ebb1bc72a69207dc1` |
| `home/.medcare_reachy/models/stt/kws/tokens.txt` | 1928 | `2d3f32311f9b692b964da3c90e830258d3e78e013cb0c992dbfb15cd5a1a71b0` |
| `home/.medcare_reachy/models/stt/silero_vad.onnx` | 643854 | `9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6` |
| `home/.medcare_reachy/models/stt/whisper/CACHEDIR.TAG` | 195 | `e8893e2dcb3f4545ef67a0a5b7b769113d38eef1aa61c7c7ba14659b02af955f` |
| `home/.medcare_reachy/models/stt/whisper/models--Systran--faster-whisper-base/refs/main` | 40 | `a071211ff6001a1e7b512994cb14383d454762c634b7ea03651a2c7de41b5117` |
| `home/.medcare_reachy/models/stt/whisper/models--Systran--faster-whisper-base/snapshots/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66/config.json` | 2309 | `56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a` |
| `home/.medcare_reachy/models/stt/whisper/models--Systran--faster-whisper-base/snapshots/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66/model.bin` | 145217532 | `d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9` |
| `home/.medcare_reachy/models/stt/whisper/models--Systran--faster-whisper-base/snapshots/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66/tokenizer.json` | 2203239 | `fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab` |
| `home/.medcare_reachy/models/stt/whisper/models--Systran--faster-whisper-base/snapshots/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66/vocabulary.txt` | 459861 | `34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913` |
| `home/.medcare_reachy/models/stt/whisper/models--Systran--faster-whisper-base/trees/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66.json` | 867 | `bfb8728fa0ba2795ccad81b6e8d9b855a528f9587d30f0aa02a7decc08086468` |

The 230 MB SenseVoice model that `medcare-reachy-all` looks for (`bridge/stt.py`) was not in `D:/medcare-kebbi` either:
without it that robot app falls back to Whisper. `medcare-reachy-current` (the default) does not need it.

## 小慈's spoken lines (`home/.medcare_reachy/lines/zh-TW`, 74 files, not in git)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `home/.medcare_reachy/lines/zh-TW/ack.json` | 31 | `ae227d1f34628902975ab85e4f3ca34cf825fa2ebc526b2a7ab4737846eab375` |
| `home/.medcare_reachy/lines/zh-TW/ack.wav` | 21318 | `60a5ffb462e684c96b480a75e6eaa67bd171811aa2cfd2bc23dc627f71fbe00a` |
| `home/.medcare_reachy/lines/zh-TW/already_taken.json` | 31 | `c8dfc82d8428768849e5ca2b63417cd2c029416ecda7bb9bdb1fb582d6bfc243` |
| `home/.medcare_reachy/lines/zh-TW/already_taken.wav` | 115188 | `57d4bcb31fc18c73990a7d777724a9cb04f6460fc67fdabc6508e6c9ec71810f` |
| `home/.medcare_reachy/lines/zh-TW/checkin_greeting.json` | 31 | `8145cfec58c8f7fa243909b2cb953c34fa2e8c7abad127ac2c1e218280a24d7f` |
| `home/.medcare_reachy/lines/zh-TW/checkin_greeting.wav` | 99034 | `77a84c6fbfe659a4750c7a91fdc7b8fd6a847ec53686854a631ac1ded02480ea` |
| `home/.medcare_reachy/lines/zh-TW/confirm_with_caregiver.json` | 31 | `bf4bb4186a04cbeb35f2330c69e059645a8d67981e372fe409275b0dd6bdfe27` |
| `home/.medcare_reachy/lines/zh-TW/confirm_with_caregiver.wav` | 270444 | `fae9cfdb65ce00e5ec24fb060627ee45eb9069caa6c11afe2d2b758f0022e69a` |
| `home/.medcare_reachy/lines/zh-TW/demo_patient_call.json` | 31 | `4b2c718743bfc24c2b21e9aa9aa16bfff3aca231e71b6ab0bcb1ddb7032e3549` |
| `home/.medcare_reachy/lines/zh-TW/demo_patient_call.wav` | 142444 | `e527a6e77767eb2c64baab89c71faa84a3e51a5349cb20494acb6461225b91a5` |
| `home/.medcare_reachy/lines/zh-TW/dose_search.json` | 31 | `eb69fb9e1d3b55a779a88ce49f3dfbff3163936a09f6d8576d23c287fb473276` |
| `home/.medcare_reachy/lines/zh-TW/dose_search.wav` | 108082 | `4708e4b5e62808c8165cee090528805154df6369d5f05a60fac749b203fe9ff1` |
| `home/.medcare_reachy/lines/zh-TW/family_no_answer.json` | 31 | `a1215636ff80b26da0c2cfa3fe3a7675dfb82ba148356d3aa48a1d28c98952ab` |
| `home/.medcare_reachy/lines/zh-TW/family_no_answer.wav` | 134788 | `d145ff7b37c650be16974f29d6d6c952e043b5088c324586351f88ddfd9a54d7` |
| `home/.medcare_reachy/lines/zh-TW/family_not_taken.json` | 31 | `271c324cbb79442841058b9c81a575ef53f1df2760a94c0ff5e24a876507593f` |
| `home/.medcare_reachy/lines/zh-TW/family_not_taken.wav` | 182444 | `eb163a4ae18cb490ef2494419934f8eba69103d0b212704d0687ea9bef94dec6` |
| `home/.medcare_reachy/lines/zh-TW/family_taken.json` | 31 | `fe668f7a1cdeff7d699e27e9f5411b3c0c33e27f99f9ffb205e3aaa784696ea4` |
| `home/.medcare_reachy/lines/zh-TW/family_taken.wav` | 199780 | `fb82d264c2b39b3c69e9adfa359a6ae1375a00c0c91d1ccf0ec7f791eef53ce4` |
| `home/.medcare_reachy/lines/zh-TW/help.json` | 31 | `69c3899e5fc57a346d365fdcc23e24c9c2e102f27e65dcd8e64690bd465ff8ae` |
| `home/.medcare_reachy/lines/zh-TW/help.wav` | 165950 | `ad9d9cf286c0e78a28426185ac187a17ddb0b83b2c4b30a15ddc6d2f48db60b5` |
| `home/.medcare_reachy/lines/zh-TW/helpline.json` | 31 | `ac955a7b763792baef52633ca2524d0e945186c5e820a127bd66894f62fa9ffe` |
| `home/.medcare_reachy/lines/zh-TW/helpline.wav` | 439740 | `86bbcecf77d9301e6e67d9d9b7994c7b0b1707ce121ef1e0e5b3f780190476bc` |
| `home/.medcare_reachy/lines/zh-TW/intake_high.json` | 31 | `b6553fb728cfe1900209fc388cd12cf025b6322768d25710a29db9262d9d65c9` |
| `home/.medcare_reachy/lines/zh-TW/intake_high.wav` | 153106 | `7cc4960894285223be2c218046f1428e6496bd763aa06402a8fe1fb117fd082e` |
| `home/.medcare_reachy/lines/zh-TW/intake_low.json` | 31 | `d9fa6c4eab6a226699e8b5867896ff78a60fece028e8a97bd587f2c2d444e7ef` |
| `home/.medcare_reachy/lines/zh-TW/intake_low.wav` | 190042 | `cedd21c744a61f75b5afae26bcc4ed5a9b53f87801c77b8748a05eb6c509a7c6` |
| `home/.medcare_reachy/lines/zh-TW/intake_mid.json` | 31 | `23ffb50743e2dc9757a89d9941e8b12ce389ed95efcc613e3b2f6d2f738cb43f` |
| `home/.medcare_reachy/lines/zh-TW/intake_mid.wav` | 113984 | `0eab629d443073e30a88e788239a1a18c537560b379da41c18debab794d0c606` |
| `home/.medcare_reachy/lines/zh-TW/meal_check.json` | 31 | `f4a005eaadee6dcb1c4d4ea5650d6ef4317a6521d848d75d81a27fd9749031e6` |
| `home/.medcare_reachy/lines/zh-TW/meal_check.wav` | 73644 | `e940be800961a156594a2cf4ccad6be6aa79cc51a3ca488a57703832db358410` |
| `home/.medcare_reachy/lines/zh-TW/meal_not_yet.json` | 31 | `2bbca69beb06f7016a81cec517b9c4df4c58474311ce99ef6f31e3906a955618` |
| `home/.medcare_reachy/lines/zh-TW/meal_not_yet.wav` | 211560 | `dc399190f134d30fd22304735435f30dc97ef78bf0d331e3db824c02421ae0a5` |
| `home/.medcare_reachy/lines/zh-TW/med_prompt_generic.json` | 31 | `6c1effe951dbe7234c0c61209167b383f445b19e408e36f970ee09edd57d259e` |
| `home/.medcare_reachy/lines/zh-TW/med_prompt_generic.wav` | 87262 | `1f04f4aaef80f6db78a95d2b8c54313ad7193acb5f12c65f8c391e1aa94f4dcf` |
| `home/.medcare_reachy/lines/zh-TW/medicine.json` | 31 | `21b2a54957e5aa7ab13b766fbae9ea10acd00d10f52f5ff1cf2fc7388f8dd09b` |
| `home/.medcare_reachy/lines/zh-TW/medicine.wav` | 96470 | `fbf9a4e41113f0f0289552809cd83eccc2d1175830270f7e5e9f5351066cb01d` |
| `home/.medcare_reachy/lines/zh-TW/medicine_invitation.json` | 31 | `2dff427ecd82e16b3f11c3c3ec710c0c3989004456d8ce77ef172e7b3f411d15` |
| `home/.medcare_reachy/lines/zh-TW/medicine_invitation.wav` | 205206 | `1f08bb6aa4e2c7fe8d298aa86e37b86c717be16356ac6483c51f903bf89cf0be` |
| `home/.medcare_reachy/lines/zh-TW/medicine_not_found.json` | 31 | `f9e8b86a4fe304efc4d3db21285cf1b506e201f2da95fa7661b1c1f5c5dc624b` |
| `home/.medcare_reachy/lines/zh-TW/medicine_not_found.wav` | 414668 | `5b402ddb4a71d9d4fdead897416185408224c128de1c97a355971f51cd42df92` |
| `home/.medcare_reachy/lines/zh-TW/not_patient.json` | 31 | `595f0cbe4d6c3c9a554ebc5ec5cb8370444ee11692259535757bd18ddb018ead` |
| `home/.medcare_reachy/lines/zh-TW/not_patient.wav` | 157334 | `7390ee659f7d17036f1fe32384ba6f8e38e9e50aee8cfc3edfe20211fe6d6520` |
| `home/.medcare_reachy/lines/zh-TW/refuse_encourage.json` | 31 | `d725c7959b1fe9d49261bca1632c16d70a8cd0fa7029f2d847fc16378479ccd8` |
| `home/.medcare_reachy/lines/zh-TW/refuse_encourage.wav` | 239272 | `d75af2f883d07644d59952d859f91cee4169b3de20159125a1084b2ed97e766c` |
| `home/.medcare_reachy/lines/zh-TW/reminder.json` | 31 | `8b22247175f156deae4417933140739ffa5daac02c46d308d79dc29c472ed8f8` |
| `home/.medcare_reachy/lines/zh-TW/reminder.wav` | 115258 | `6cd9aaf479eec1a75a63943d8fd37ff460641151fb91a59d391172450dba176c` |
| `home/.medcare_reachy/lines/zh-TW/repeat.json` | 31 | `b5886c815a21bf602ca11dbeb6557311977b16bf307590154da3659235a7fd0d` |
| `home/.medcare_reachy/lines/zh-TW/repeat.wav` | 145484 | `f5e4c433c740169d27f5444efd74a472148c22a37997519c81202a2a53f88854` |
| `home/.medcare_reachy/lines/zh-TW/rest.json` | 31 | `2b61d33a8501740aebdd09485b480b43ed388c51307729ca7d3130b9ff9e532f` |
| `home/.medcare_reachy/lines/zh-TW/rest.wav` | 107244 | `2ced406a0a48fcf3af69d7226d0822f62c4d0a9c8a5edbee8772a1d4a7ee526e` |
| `home/.medcare_reachy/lines/zh-TW/retry_limit.json` | 31 | `39b6bb3098422ec85db6087416462adca2f58ae35b9b27436cd7324c57a22457` |
| `home/.medcare_reachy/lines/zh-TW/retry_limit.wav` | 91138 | `f68eb3f7f3d5c905a880980b2bb9801e64d8c3d7fe4e64d44677e723319ad48f` |
| `home/.medcare_reachy/lines/zh-TW/say_when_done.json` | 31 | `733830554181516b931a0afe0b36b7cb2ca4e42f3e71ad67f7b126ad0f560bd1` |
| `home/.medcare_reachy/lines/zh-TW/say_when_done.wav` | 112476 | `3ab1f3b277db54970e132a827bcf48677b2e7a0894e74084d9ead23f166fe775` |
| `home/.medcare_reachy/lines/zh-TW/searching.json` | 31 | `6098e3f3e99d06735b0c2c98dab95c328253fe4cb5a42c76de62d6e683df4e5d` |
| `home/.medcare_reachy/lines/zh-TW/searching.wav` | 112944 | `ef05bb5e327a56a9d9fb39e29a792a8fad4f96745652b9d8ac795c1ed9f2ca13` |
| `home/.medcare_reachy/lines/zh-TW/thanks.json` | 31 | `f8cf5edd4f30f8724547eaf4fce1a4f96d29ad43dfd2db4d45a503f625d6d468` |
| `home/.medcare_reachy/lines/zh-TW/thanks.wav` | 36968 | `de6bdaf1cad8db383add2d07d192a1b87b8bbd0261edfb2a0348dbfeacf7e064` |
| `home/.medcare_reachy/lines/zh-TW/thinking_1.json` | 31 | `7ec93b194dce80f44832c42d9ae120b57320f5f4cb151166343f86ecafb30c70` |
| `home/.medcare_reachy/lines/zh-TW/thinking_1.wav` | 60442 | `0e4b398f3b854d9b5764a413c6227b3450cfbe8fbc2b21d0f14445fbe38c8fa4` |
| `home/.medcare_reachy/lines/zh-TW/thinking_2.json` | 31 | `e0356b08f2fdc468dd732023133f0785b8e0b1fac62072c9b38f90bcb1b50988` |
| `home/.medcare_reachy/lines/zh-TW/thinking_2.wav` | 58928 | `b41f0f81a4b90f2a7ed515ecd60db3674d00de4dacbfee9de568e9951e1c2d70` |
| `home/.medcare_reachy/lines/zh-TW/thinking_3.json` | 31 | `10afb0f53ab12f46f13730abd83b8d24cd18ffa811475c963b4cebbff939da34` |
| `home/.medcare_reachy/lines/zh-TW/thinking_3.wav` | 53740 | `90a2c6ab76ae4dd957d6bda07e15bde820f4bf5def20fa8f97dcdc9e1f4b35b8` |
| `home/.medcare_reachy/lines/zh-TW/waiting_for_patient.json` | 31 | `a969db5c94abaa2b671591cee64bb6ea617554fea8b9f40b7425ff3e19b2d810` |
| `home/.medcare_reachy/lines/zh-TW/waiting_for_patient.wav` | 127864 | `2d40ee990f309082745ab22fa2ac833076a954b24771c65f01d14bb04daf4e6f` |
| `home/.medcare_reachy/lines/zh-TW/waiting_for_tablet.json` | 31 | `d5fb9db7c6f91d14b27d8d68347e61b15774292a932151fa3aec73cbcfac3d0e` |
| `home/.medcare_reachy/lines/zh-TW/waiting_for_tablet.wav` | 88022 | `4662b3423a09347d53a27346c815ddc08e883696112038e46c23bba611ba1b61` |
| `home/.medcare_reachy/lines/zh-TW/wake_ack.json` | 31 | `ee29d3a4b6f867b36826d291c36b82dfeebfef89d79a90cbd47160c812c3b789` |
| `home/.medcare_reachy/lines/zh-TW/wake_ack.wav` | 60830 | `f5a21b6d2697c54e23bc866916c8a1f699906681f446b434836b3f5f48580741` |
| `home/.medcare_reachy/lines/zh-TW/wake_greeting.json` | 31 | `1bbe2857a15a04afb99a47f7622840c371745a54310a862bb4346d0b67379ff7` |
| `home/.medcare_reachy/lines/zh-TW/wake_greeting.wav` | 74656 | `ea0b3e7a1f9241612463b6bde8d6f5bfa5b4344dac8f79276aa3765c6c5d5f62` |
| `home/.medcare_reachy/lines/zh-TW/wind_down.json` | 31 | `106580eefca5ef68a4eeee536dca841210868f7ea8ed45d81dd2096e615afd59` |
| `home/.medcare_reachy/lines/zh-TW/wind_down.wav` | 97108 | `bbd6116b28e99f183ccdbb3e366d832e37f818533a4b3a385d8fc99059a2fcd1` |

## Spoken medicine names (`home/.medcare_kebbi/clips`, 7 files, not in git; a patient's medicines: private)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `home/.medcare_kebbi/clips/manifest.json` | 4089 | `03851dcb288d83aea815c605213894e8fe3424fc616d2768f96dbfeca8c531f9` |
| `home/.medcare_kebbi/clips/zh-TW/med_11_1.json` | 31 | `0a29f466ebed77cd8b6084879eb491ddd0f4a8b305b0e8c158ed3d076dc5d008` |
| `home/.medcare_kebbi/clips/zh-TW/med_11_1.wav` | 242444 | `0f08eff41783508db9d4144fc431ea75dc9750c60cae6f69e3b436c2818a7c36` |
| `home/.medcare_kebbi/clips/zh-TW/med_17_1.json` | 31 | `0a29f466ebed77cd8b6084879eb491ddd0f4a8b305b0e8c158ed3d076dc5d008` |
| `home/.medcare_kebbi/clips/zh-TW/med_17_1.wav` | 192044 | `6e67df3b260a154f5dc86436eead41079bf162022d0c249cacad36d4bdd39d50` |
| `home/.medcare_kebbi/clips/zh-TW/med_18_1.json` | 31 | `fec7760b2c019d42b2cb3bd89d9d5df4cb13cb5a6fc7fd380128f434a849e0c0` |
| `home/.medcare_kebbi/clips/zh-TW/med_18_1.wav` | 453644 | `cf17612ae000c4c345f8288c68b189312e02cabcf72df2e4e9025a2c61a30a88` |

`home/signing.keystore` (the key that signs `tw.medcare.kebbi`, so the Kebbi Air accepts updates from this port too) was
copied as well: 2566 bytes, the same file. Its password is in `build.ps1`.

## Copied from C: so that the port builds and checks on its own

- `nuwa-sdk/`: NUWA's robot SDK 2.1.0.08 (2021-07-08), from `C:/medcareai/kebbi-research/nuwasdk-aar`: the `.aar` itself
  and the parts `build.ps1` compiles against (`classes.jar` and five jars from `libs/`; the two Apache http jars are
  left out, as `build.ps1` always did). The `.aar`'s SHA-256 starts `0afb85c4` and ends `e8b9`, as the copy NUWA ships
  for the Kebbi 3 on GitHub (nuwarobotics/NuwaSDKSkillExample), which is Apache-2.0. Its `classes.jar` and jars are the
  ones inside the `.aar`.
- `device/team/` (copied from `C:/medcareai/kebbi-research/kebbi-head-arm-zip/`, identical): the team's measurements on a Kebbi Air that `device/kebbi-air.json` cites: `arm_calibration.json`
  (arm limits, measured 8 Nov 2026) and `KEBBI_HEAD_ARM_CONTROL.md` (motor numbers, SDK ranges, the ±25°/±10° neck).

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `nuwa-sdk/NuwaSDK-2021-07-08_1058_2.1.0.08_e21fe7.aar` | 1668304 | `0afb85c47c10fc58394f8219a344b7bf1ed35c55fac7e25b67d09018bcbae8b9` |
| `nuwa-sdk/aar/AndroidManifest.xml` | 703 | `1c4a473625f9196f78148908b5d51e1d3377a2b74a78400fa80a1708e96afdcf` |
| `nuwa-sdk/aar/classes.jar` | 745346 | `0825ab54f16b36131b49f1a8c2655a83069090c938dbe8f6945c9e5fb09cf3da` |
| `nuwa-sdk/aar/libs/cameraservice-common-v0.1.1.2_0807f46e.jar` | 23233 | `e111184e24c2a21accf0fbf486fa9b1a59760bebdb85eb9e82efe3befe720b21` |
| `nuwa-sdk/aar/libs/cameraservice-sdk-187034de.jar` | 20254 | `3a1699a218cc51afb5f38861753a2134392ffc6146e38fd49de61269746ac2eb` |
| `nuwa-sdk/aar/libs/voice-common-debug.jar` | 10470 | `9066b513b2ba94f8f1a1dcc9477234b01ab6bbcb14a0a4c81c2d9b101dde19c8` |
| `nuwa-sdk/aar/libs/voice-interfaces-debug.jar` | 11920 | `d9117d6c2639d8d23bee6155b8e119e08ca131314ec7581f5e86f064cbef9fa4` |
| `nuwa-sdk/aar/libs/voice-sdk-debug.jar` | 11100 | `26e5f9a0c961b4a86d7e620fe234c33088bf26fb1496ff32e54740dd6da45038` |
| `device/team/arm_calibration.json` | 968 | `6325072800478797dff9e11f84ea0b603be9008ac6351d32c6a04b173b2a792a` |
| `device/team/KEBBI_HEAD_ARM_CONTROL.md` | 13974 | `d6cf182cf1f36ecd695bf16c0e842f314cc8eb0171c13a9f6c6b065a89dba280` |

To check later that every file listed here is still the same (Git Bash, in this folder):

```sh
grep -E '^\| `[^`]+` \| [0-9]+ \| `[0-9a-f]{64}` \|$' PROVENANCE.md | awk -F'`' '{print $4"  "$2}' | sha256sum -c --quiet && echo same
```

## Built apps

`medcare-kebbi.apk` 0.9.0 (28 Dec 2026, the Kebbi 3 profile, subtitles, pages by voice and the login by itself; built, not installed).

`apk/medcare-kebbi-3-0.7.0.apk` (21 Dec 2026, the Kebbi 3 profile, her eyes look at a face; the same file as `medcare-kebbi.apk`; built, not
installed). Before it `apk/medcare-kebbi-3-0.6.0.apk` (the Kebbi 3 profile) and `apk/medcare-kebbi-air-0.6.0.apk`
(the Kebbi Air profile). Those two 0.6.0. All targetSdk 28, signed with `home/signing.keystore`.
