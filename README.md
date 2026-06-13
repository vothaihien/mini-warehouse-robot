# mini-warehouse-robot

Dự án môn học máy nâng cao.

## Hướng dẫn chạy ứng dụng

### 1. Tạo và kích hoạt môi trường ảo (venv)
- **Tạo môi trường ảo**:
  ```bash
  python -m venv .venv
  ```
- **Kích hoạt trên Windows (PowerShell/CMD)**:
  ```powershell
  .\.venv\Scripts\activate
  ```
- **Kích hoạt trên Linux/macOS**:
  ```bash
  source .venv/bin/activate
  ```

### 2. Cài đặt thư viện
```bash
pip install numpy matplotlib seaborn streamlit pyyaml pytest
```

### 3. Chạy giao diện trực quan (Dashboard)
```bash
streamlit run dashboard/app.py
```

### 4. Huấn luyện Agent
```bash
python experiments/train.py --agent <q_learning|double_q|sarsa|random> --episodes 2000
```

### 5. Đánh giá Agent
```bash
python experiments/evaluate.py --agent <q_learning|double_q|sarsa|heuristic|random>
```
