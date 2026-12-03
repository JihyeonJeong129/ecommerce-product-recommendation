# data/

원본 CSV는 용량(약 2.4GB)과 재배포 조건 때문에 저장소에 포함하지 않습니다. 저장소 루트에서 아래 명령을 실행하면 이 폴더 아래 `rees46-cosmetics/`에 월별 파일 5개가 저장됩니다.

```bash
python scripts/download_data.py --extract
```

Kaggle에서 받은 `archive.zip`을 쓰는 경우에는 압축을 풀어 같은 폴더에 두거나, `--data-dir`에 zip 파일 경로를 직접 넘기면 됩니다.

```
data/rees46-cosmetics/
├── 2019-Oct.csv   2019-Nov.csv   2019-Dec.csv   # Train
├── 2020-Jan.csv                                 # Val
└── 2020-Feb.csv                                 # Test
```
