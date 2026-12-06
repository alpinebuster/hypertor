# CONTINUAL DARKFLOW DATASETS

The **CONTINUAL DARKFLOW DATASETS** are designed for continual learning research on encrypted traffic analysis and darknet traffic understanding. The datasets support both:

* **Binary detection tasks** for distinguishing normal and anonymized traffic.
* **Multi-class classification tasks** for identifying different proxy and tunneling protocols.

The dataset is constructed from flow-level traffic sequences and uses normalized temporal and packet-level statistical features for model training and evaluation.

---

## 1. Detection Task

Binary detection labels:

| Index | Label        |
| ----: | ------------ |
|     0 | nontor       |
|     1 | tor-over-vpn |

---

## 2. Classification Task

Traffic class mapping:

| Class ID | Label      |
| -------: | ---------- |
|        0 | ss_pos     |
|        1 | tor_pos    |
|        2 | trojan_pos |
|        3 | vless_pos  |
|        4 | vmess_pos  |

---

## 3. Features Used

The following packet-sequence features are used:

```python
[
    "dir_seq",
    "norm_len",
    "norm_usec",
    "norm_iat",
    "signed_norm_len",
    "signed_norm_usec",
]
```

### Feature Description

| Feature Name       | Description                                |
| ------------------ | ------------------------------------------ |
| `dir_seq`          | Packet direction sequence                  |
| `norm_len`         | Normalized packet length                   |
| `norm_usec`        | Normalized packet timestamp (microseconds) |
| `norm_iat`         | Normalized inter-arrival time              |
| `signed_norm_len`  | Signed normalized packet length            |
| `signed_norm_usec` | Signed normalized timestamp                |
