# Đối chiếu v0.2.0 test và MyDataset (realworld) — bảng số liệu

> **Nguồn số**
>
> - v0.2.0 test: `data/processed/cosmetics-ds0.2.0-pl0.2.0-srccosmetics@0.1.0-e616c1e3/eda/02_label_aspect_distribution.csv`; `experiments/cafebert/lora/exp027/results/43e40f61/metrics.json`; `experiments/qwen3-4b-instruct-2507/prompt-cot/exp009/results/7cf3331e/metrics.json`.
> - MyDataset: `data/raw/realworld/v0.1.0/shoppe_absa.csv`; `experiments/realworld/cafebert_exp027/a07f1c22/metrics.json`; `experiments/realworld/qwen3_4b_exp009/27c3fa64/metrics.json`; bảng phân bố nhãn lấy từ `presentations/realworld_presentation_v1.md` §2.1.
>
> **Hai protocol**
>
> - **Paper protocol** = cách công bố đếm: chỉ giữ ô mà **cả gold và prediction** đều là POS/NEG. Mẫu số phụ thuộc model.
> - **Fixed set protocol** = `all` protocol trong code: mọi ô có gold khác neutral; mẫu số cố định 11.161 ô ở v0.2.0 test, không phụ thuộc model.
>
> **Quy ước:** số theo % dùng dấu phẩy thập phân. "Mention" = gold positive hoặc negative (neutral đã bị drop khi chấm). `mention/review` = tổng số ô mention ÷ số review. Ở MyDataset, **1 ô = 1,67 pp**.

## 0. Raw hay processed?

- **Tập chấm benchmark là raw.** `test` 1.623 dòng của v0.2.0 giống từng ký tự `data/raw/cosmetics/v0.1.0/data_test.csv`: 0 dòng lệch văn bản, 0 ô lệch nhãn; `eval_lock` sha256 `af349bf5…`. Mọi số ở cột **v0.2.0 test** là số trên **raw test**.
- **Train/val đã qua pipeline v0.2.0.** `run_meta.json` của `exp027` ghi `train` **12.268**, `val` **1.535** (raw trước làm sạch: 12.981 / 1.623). Clean chỉ sửa train/val: bỏ **706** dòng train (trong đó **226** dòng trùng test) và **86** dòng val; test bỏ **0** dòng.
- **MyDataset là raw.** `data/raw/realworld/v0.1.0/shoppe_absa.csv`, 60 dòng, không qua pipeline.

Hệ quả: phép so là **raw test (benchmark) vs raw MyDataset**, không phải "test sạch vs realworld bẩn". Vì 226 dòng trùng test đã bị loại khỏi train, benchmark **không** bị rò rỉ test; khác biệt còn lại đến từ **mẫu và phân bố nhãn**.

## 1. Bảng tổng hợp

| Chỉ số               | v0.2.0 test | MyDataset (realworld) |
| -------------------- | ----------: | --------------------: |
| Số review            |       1.623 |                    60 |
| Số nhãn (review × 7) |      11.361 |                   420 |
| Positive             |      20,23% |                33,10% |
| Negative             |       4,15% |                31,67% |
| Neutral              |       1,76% |                 0,00% |
| Không nhắc tới       |      73,87% |                35,24% |
| Mention (pos+neg)    |      24,37% |                64,76% |
| Khía cạnh / Đánh giá |        1,71 |                  4,53 |
| Negative / Khía cạnh |      17,01% |                48,90% |

Ghi chú: `mention/review` của v0.2.0 test tính trên **pos+neg** (2.769/1.623 = 1,71). Nếu tính cả neutral (code ≠ 0) thì là 2.969/1.623 = **1,83**.

## 2. Bảng dịch chuyển theo từng khía cạnh

Đơn vị: **% trên số review của khía cạnh** (1.623 ở v0.2.0 test, 60 ở MyDataset). Mỗi ô ghi `v0.2.0 → MyDataset`.

Đơn vị: %

| Khía cạnh | Pos: v0.2.0 → MyDataset | Neg: v0.2.0 → MyDataset | Not mentioned: v0.2.0 → MyDataset |
| ------------ | ----------------------: | ----------------------: | --------------------------------: |
| Stayingpower | 8,69 → 31,67 | 5,92 → 33,33 | 82,93 → 35,00 |
| Texture | 21,32 → 33,33 | 5,11 → 33,33 | 69,62 → 33,33 |
| Smell | 15,53 → 31,67 | 2,96 → 30,00 | 80,53 → 38,33 |
| Price | 19,78 → 31,67 | 0,37 → 30,00 | 79,79 → 38,33 |
| Colour | 38,32 → 36,67 | 3,33 → 36,67 | 55,21 → 26,67 |
| Shipping | 20,58 → 30,00 | 10,72 → 28,33 | 67,10 → 41,67 |
| Packing | 17,38 → 36,67 | 0,62 → 30,00 | 81,89 → 33,33 |
| **Tổng** | **20,23 → 33,10** | **4,15 → 31,67** | **73,87 → 35,24** |

Ghi chú: v0.2.0 test còn neutral (stayingpower 2,46 · texture 3,94 · smell 0,99 · price 0,06 · colour 3,14 · shipping 1,60 · packing 0,12) nên `pos + neg + not_mentioned < 100%`. MyDataset không có neutral nên mỗi dòng cộng đủ 100%.

## 3. Phân bố nhãn gold của MyDataset

Nguồn: `presentations/realworld_presentation_v1.md` §2.1 (số ô; % mention tính trên 60 review mỗi khía cạnh).

| Khía cạnh    | Không nhắc tới | Positive | Negative |    Tổng | % mention |
| ------------ | -------------: | -------: | -------: | ------: | --------: |
| Stayingpower |             21 |       19 |       20 |      60 |     65,00 |
| Texture      |             20 |       20 |       20 |      60 |     66,67 |
| Smell        |             23 |       19 |       18 |      60 |     61,67 |
| Price        |             23 |       19 |       18 |      60 |     61,67 |
| Colour       |             16 |       22 |       22 |      60 |     73,33 |
| Shipping     |             25 |       18 |       17 |      60 |     58,33 |
| Packing      |             20 |       22 |       18 |      60 |     66,67 |
| **Tổng**     |        **148** |  **139** |  **133** | **420** | **64,76** |

Tỉ lệ có nhắc tới: **64,76%** (272/420). Không có ô neutral, không có ô không đọc được.

## 4. Acc và F1 của top-1 encoder / top-1 LLM trên hai protocol

Top-1 encoder: `cafebert/lora/exp027`. Top-1 LLM: `qwen3-4b-instruct-2507/prompt-cot/exp009`. F1 macro = trung bình trên 14 cặp (7 khía cạnh × 2 sắc thái).

| Model                     | Paper protocol — Acc macro | Paper protocol — F1 macro | Fixed set protocol — Acc macro | Fixed set protocol — F1 macro |
| ------------------------- | -------------------------: | ------------------------: | -----------------------------: | ----------------------------: |
| CafeBERT exp027 (encoder) |                      98,56 |                     92,70 |                          98,20 |                         88,60 |
| Qwen3-4B exp009 (LLM)     |                      97,77 |                     92,80 |                          93,46 |                         78,40 |

Ghi chú: Paper protocol chấm trên **2.744 ô** (CafeBERT) và **2.324 ô** (Qwen), nên hai cột F1 paper không phải so sánh trực tiếp: Qwen bỏ trả lời nhiều ô khó hơn nên mẫu số nhỏ hơn. Fixed set protocol chấm trên cùng **11.161 ô** cho cả hai model.

## 5. Acc theo từng khía cạnh (top-1 encoder / top-1 LLM)

Đơn vị: **%**.

| Khía cạnh    | CafeBERT · Paper | CafeBERT · Fixed | Qwen · Paper | Qwen · Fixed |
| ------------ | ---------------: | ---------------: | -----------: | -----------: |
| Stayingpower |            98,72 |            99,18 |        96,15 |        93,24 |
| Texture      |            98,60 |            97,11 |        96,86 |        89,67 |
| Smell        |            97,30 |            98,94 |        97,44 |        95,33 |
| Price        |            98,76 |            98,89 |        98,49 |        95,19 |
| Colour       |            98,65 |            97,26 |        98,82 |        91,41 |
| Shipping     |            98,21 |            98,37 |        98,72 |        96,74 |
| Packing      |            99,65 |            97,66 |        97,90 |        92,66 |
| **Macro**    |        **98,56** |        **98,20** |    **97,77** |    **93,46** |

## 6. F1 Pos / Neg / Macro theo từng khía cạnh

Mỗi ô ghi theo thứ tự **Pos / Neg / Macro**, đơn vị **%**. Macro của một khía cạnh = trung bình F1 positive và F1 negative của khía cạnh đó.

| Khía cạnh    | CafeBERT · Paper (Pos / Neg / Macro) | CafeBERT · Fixed (Pos / Neg / Macro) | Qwen · Paper (Pos / Neg / Macro) | Qwen · Fixed (Pos / Neg / Macro) |
| ------------ | ------------------------------------ | ------------------------------------ | -------------------------------- | -------------------------------- |
| Stayingpower | 98,90 / 98,40 / 98,65                | 96,20 / 97,40 / 96,80                | 96,10 / 96,20 / 96,15            | 67,90 / 79,20 / 73,55            |
| Texture      | 99,10 / 96,40 / 97,75                | 95,30 / 90,50 / 92,90                | 97,90 / 93,40 / 95,65            | 79,10 / 75,50 / 77,30            |
| Smell        | 98,40 / 92,00 / 95,20                | 96,60 / 92,00 / 94,30                | 98,40 / 93,30 / 95,85            | 84,40 / 87,50 / 85,95            |
| Price        | 99,40 / 33,30 / 66,35                | 97,50 / 25,00 / 61,25                | 99,20 / 60,00 / 79,60            | 87,30 / 46,20 / 66,75            |
| Colour       | 99,30 / 91,70 / 95,50                | 97,00 / 87,70 / 92,35                | 99,40 / 92,50 / 95,95            | 89,90 / 81,90 / 85,90            |
| Shipping     | 98,60 / 97,40 / 98,00                | 97,20 / 95,40 / 96,30                | 99,00 / 98,10 / 98,55            | 94,30 / 93,70 / 94,00            |
| Packing      | 99,80 / 94,70 / 97,25                | 94,20 / 78,30 / 86,25                | 98,90 / 76,90 / 87,90            | 84,10 / 46,50 / 65,30            |

Ghi chú: `price` và `packing` ở v0.2.0 test chỉ có **6** và **10** ô negative, nên F1 của hai khía cạnh này rất dễ nhảy khi một ô đổi nhãn. Đọc chúng bằng support, không bằng F1 đơn thuần.

## Phụ lục A — Số ô gold v0.2.0 test theo khía cạnh

| Khía cạnh    |  Positive | Negative | Neutral | Không nhắc |       Tổng |
| ------------ | --------: | -------: | ------: | ---------: | ---------: |
| Stayingpower |       141 |       96 |      40 |      1.346 |      1.623 |
| Texture      |       346 |       83 |      64 |      1.130 |      1.623 |
| Smell        |       252 |       48 |      16 |      1.307 |      1.623 |
| Price        |       321 |        6 |       1 |      1.295 |      1.623 |
| Colour       |       622 |       54 |      51 |        896 |      1.623 |
| Shipping     |       334 |      174 |      26 |      1.089 |      1.623 |
| Packing      |       282 |       10 |       2 |      1.329 |      1.623 |
| **Tổng**     | **2.298** |  **471** | **200** |  **8.392** | **11.361** |

## Phụ lục B — Support (gold Positive / Negative) cho bảng 6

| Khía cạnh    | v0.2.0 test (Pos / Neg) | MyDataset (Pos / Neg) |
| ------------ | ----------------------: | --------------------: |
| Stayingpower |                141 / 96 |               19 / 20 |
| Texture      |                346 / 83 |               20 / 20 |
| Smell        |                252 / 48 |               19 / 18 |
| Price        |                 321 / 6 |               19 / 18 |
| Colour       |                622 / 54 |               22 / 22 |
| Shipping     |               334 / 174 |               18 / 17 |
| Packing      |                282 / 10 |               22 / 18 |
| **Tổng**     |         **2.298 / 471** |         **139 / 133** |

Ghi chú: support trong Phụ lục B là support trên **Fixed set protocol**. Support của **Paper protocol** nhỏ hơn và phụ thuộc model (ví dụ `price` negative còn 4 ô ở cả hai model), nên không dùng để đọc trực tiếp cột Paper ở bảng 6.
