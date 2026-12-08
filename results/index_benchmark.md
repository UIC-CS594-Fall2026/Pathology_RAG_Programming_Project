| engine      | index    | params                           |   recall@10 |   latency_ms |   build_s |   short_results |
|:------------|:---------|:---------------------------------|------------:|-------------:|----------:|----------------:|
| faiss       | FLAT     | exact                            |      1      |       0.2747 |    0.0021 |               0 |
| faiss       | HNSW     | M=16, efSearch=10                |      0.9516 |       0.0372 |    0.5137 |               0 |
| faiss       | HNSW     | M=16, efSearch=16                |      0.9807 |       0.0443 |    0.5137 |               0 |
| faiss       | HNSW     | M=16, efSearch=32                |      0.998  |       0.0502 |    0.5137 |               0 |
| faiss       | HNSW     | M=16, efSearch=64                |      0.9999 |       0.0869 |    0.5137 |               0 |
| faiss       | HNSW     | M=16, efSearch=128               |      1      |       0.1306 |    0.5137 |               0 |
| faiss       | HNSW     | M=32, efSearch=10                |      0.9576 |       0.0344 |    0.5236 |               0 |
| faiss       | HNSW     | M=32, efSearch=16                |      0.9848 |       0.0429 |    0.5236 |               0 |
| faiss       | HNSW     | M=32, efSearch=32                |      0.9991 |       0.0595 |    0.5236 |               0 |
| faiss       | HNSW     | M=32, efSearch=64                |      1      |       0.1071 |    0.5236 |               0 |
| faiss       | HNSW     | M=32, efSearch=128               |      1      |       0.1418 |    0.5236 |               0 |
| faiss       | IVF_FLAT | nlist=64, nprobe=1               |      0.5556 |       0.0236 |    0.0815 |               0 |
| faiss       | IVF_FLAT | nlist=64, nprobe=2               |      0.7619 |       0.0221 |    0.0815 |               0 |
| faiss       | IVF_FLAT | nlist=64, nprobe=4               |      0.9007 |       0.0318 |    0.0815 |               0 |
| faiss       | IVF_FLAT | nlist=64, nprobe=8               |      0.9763 |       0.1148 |    0.0815 |               0 |
| faiss       | IVF_FLAT | nlist=64, nprobe=16              |      0.9971 |       0.0758 |    0.0815 |               0 |
| faiss       | IVF_FLAT | nlist=64, nprobe=32              |      0.9994 |       0.1327 |    0.0815 |               0 |
| milvus-lite | FLAT     | exact                            |      1      |      15.9743 |    1.5699 |               0 |
| milvus-lite | HNSW     | M=16, efConstruction=200, ef=10  |      0.9529 |       9.6014 |    1.6057 |               0 |
| milvus-lite | HNSW     | M=16, efConstruction=200, ef=16  |      0.9807 |       9.3881 |    1.6057 |               0 |
| milvus-lite | HNSW     | M=16, efConstruction=200, ef=32  |      0.998  |       9.0585 |    1.6057 |               0 |
| milvus-lite | HNSW     | M=16, efConstruction=200, ef=64  |      0.9999 |       9.2568 |    1.6057 |               0 |
| milvus-lite | HNSW     | M=16, efConstruction=200, ef=128 |      1      |       9.7527 |    1.6057 |               0 |
| milvus-lite | IVF_FLAT | nlist=64, nprobe=1               |      0.4709 |       9.3252 |    1.5556 |              31 |
| milvus-lite | IVF_FLAT | nlist=64, nprobe=2               |      0.6627 |       9.2638 |    1.5556 |               0 |
| milvus-lite | IVF_FLAT | nlist=64, nprobe=4               |      0.8267 |       9.5517 |    1.5556 |               0 |
| milvus-lite | IVF_FLAT | nlist=64, nprobe=8               |      0.9373 |       8.6773 |    1.5556 |               0 |
| milvus-lite | IVF_FLAT | nlist=64, nprobe=16              |      0.9862 |       9.4349 |    1.5556 |               0 |
| milvus-lite | IVF_FLAT | nlist=64, nprobe=32              |      0.9983 |       9.3639 |    1.5556 |               0 |