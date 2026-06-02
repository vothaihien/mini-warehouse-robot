# mini-warehouse-robot

Dự án môn học máy nâng cao.

## Hướng dẫn chạy ứng dụng

### 1. Kích hoạt môi trường ảo (venv)
- **Windows**:
  ```bash
  .venv\Scripts\activate
  ```
- **Linux/macOS**:
  ```bash
  source .venv/bin/activate
  ```

### 2. Cài đặt thư viện
```bash
pip install numpy matplotlib seaborn streamlit pyyaml
```

### 3. Chạy giao diện trực quan (Dashboard)
```bash
streamlit run dashboard/app.py
```

### 4. Huấn luyện Agent
```bash
python experiments/train.py --agent <q_learning|double_q|sarsa> --episodes 2000
```

### 5. Đánh giá Agent
```bash
python experiments/evaluate.py --agent <q_learning|double_q|sarsa>
```
