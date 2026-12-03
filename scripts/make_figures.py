"""보고서 그림 생성 코드.

사용법 (저장소 루트에서):
    python scripts/make_figures.py [--result-dir results] [--out-dir figures] [--font "Malgun Gothic"]

- 입력은 run_experiments.py가 만든 results/의 CSV이다.
- 한글 글꼴은 --font로 지정하거나, 설치된 글꼴 중 Malgun Gothic → NanumGothic → Noto Sans CJK KR →
  AppleGothic 순서로 자동 선택한다. 

보고서에 들어간 그림(그림 속 글자도 보고서에 실린 이미지와 같게 유지)
    fig1_pipeline.png          그림 1  전체 파이프라인
    fig2_algorithm.png         그림 2  알고리즘별 NDCG@20, Recall@20 (Test)
    fig3_popularity_group.png  그림 3  인기 그룹별 Recall@20 (Test)
    fig4_behavior.png          그림 4  행동 조합별 NDCG@20 (Test)
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

REPO_DIR = Path(__file__).resolve().parents[1]
FONT_CANDIDATES = ['Malgun Gothic', 'NanumGothic', 'Noto Sans CJK KR', 'AppleGothic']

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--result-dir', default=str(REPO_DIR / 'results'))
parser.add_argument('--out-dir', default=str(REPO_DIR / 'figures'))
parser.add_argument('--font', default=None, help='한글 글꼴 이름 (기본: 설치된 후보 중 자동 선택)')
args = parser.parse_args()

RESULT_DIR = args.result_dir
if not os.path.isfile(os.path.join(RESULT_DIR, 'track1_1_algorithm.csv')):
    sys.exit(f'{RESULT_DIR}에 결과 CSV가 없다. run_experiments.py를 먼저 실행하거나 --result-dir을 지정한다.')
OUT_DIR = args.out_dir
os.makedirs(OUT_DIR, exist_ok=True)

installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = args.font or next((name for name in FONT_CANDIDATES if name in installed), None)
if FONT is None:
    FONT = 'DejaVu Sans'
    warnings.warn('한글 글꼴을 찾지 못해 그림의 한글이 깨질 수 있다. --font로 설치된 한글 글꼴을 지정한다.')

plt.rcParams.update({'font.family': FONT, 'axes.unicode_minus': False, 'font.size': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False})
COLOR = {'pop': '#8d99a6', 'cooc': '#1f6f8b', 'icf': '#e07a1f', 'mf': '#7b5ea7',
         'cpop': '#b9c2cc', 'cicf': '#f2b36b'}


def save(name, dpi=220):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=dpi)
    plt.close()
    print('saved', name)


def read(name):
    return pd.read_csv(os.path.join(RESULT_DIR, name), encoding='utf-8-sig')


# Test, 재구매 제외 정답, 전체 평가 사용자 기준 표
alg = read('track1_1_algorithm.csv')
alg = alg[(alg.split == 'test') & (alg.truth_rule == 'no_repurchase') &
          (alg.user_group == 'all_users')].set_index('model')

# ---------------------------------------------------------------- 그림 1: 파이프라인
fig, ax = plt.subplots(figsize=(4.9, 1.45))
ax.axis('off')
ax.set_xlim(0, 100)
ax.set_ylim(0, 30)
boxes = [(1, '원본 로그\n(5개월)', '#eef1f4'),
         (21, '전처리\n중복·음수가격 제거', '#eef1f4'),
         (41, '시간 분할\nTrain/Val/Test', '#eef1f4'),
         (61, '사용자×제품\n점수 표 (CSR)', '#d9ecf3'),
         (81, '추천 모델\n(기준선 2종,\n알고리즘 3종)', '#fbe3c8')]
for x, text, color in boxes:
    ax.add_patch(FancyBboxPatch((x, 10), 17, 14, boxstyle='round,pad=0.4',
                                fc=color, ec='#555', lw=.8))
    ax.text(x + 8.5, 17, text, ha='center', va='center', fontsize=6.6)
for x in (18.6, 38.6, 58.6, 78.6):
    ax.annotate('', xy=(x + 2.4, 17), xytext=(x, 17), arrowprops=dict(arrowstyle='->', lw=1))
ax.text(50, 4, '평가: Val(1월)로 설정 선택 → Test(2월) 1회 평가 · Recall@K, NDCG@K, Coverage, 인기 그룹별 Recall',
        ha='center', fontsize=6.4, color='#333')
save('fig1_pipeline.png')

# ---------------------------------------------------------------- 그림 2: 알고리즘 비교
order = ['popularity', 'cooccurrence', 'item_cf', 'cluster_item_cf', 'mf', 'cluster_popularity']
label = {'popularity': '인기순', 'cooccurrence': 'Co-occ.', 'item_cf': 'Item\nCF',
         'cluster_item_cf': '군집별\nItem CF', 'mf': 'MF', 'cluster_popularity': '군집별\n인기순'}
colors = [COLOR['pop'], COLOR['cooc'], COLOR['icf'], COLOR['cicf'], COLOR['mf'], COLOR['cpop']]
fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.0))
for ax, metric in zip(axs, ['NDCG@20', 'Recall@20']):
    values = [alg.loc[m, metric] for m in order]
    ax.bar(range(6), values, color=colors, width=.7)
    for i, v in enumerate(values):
        ax.text(i, v + .0008, f'{v:.3f}', ha='center', fontsize=5.8)
    ax.axhline(alg.loc['popularity', metric], color='k', ls=':', lw=.8)  # 점선: 인기순
    ax.set_xticks(range(6))
    ax.set_xticklabels([label[m] for m in order], fontsize=5.8)
    ax.set_title(metric, fontsize=9)
    ax.set_ylim(0, max(values) * 1.18)
save('fig2_algorithm.png')

# ---------------------------------------------------------------- 그림 3: 인기 그룹별 Recall@20
four = ['popularity', 'cooccurrence', 'item_cf', 'cluster_item_cf']
fig, ax = plt.subplots(figsize=(4.3, 2.2))
for j, (group, name) in enumerate([('popular', '인기 제품'), ('medium', '중간 제품'),
                                   ('unpopular', '비인기 제품')]):
    values = [alg.loc[m, f'Recall@20 ({group})'] for m in four]
    xs = np.arange(4) + (j - 1) * .27
    ax.bar(xs, values, width=.26, label=name, color=['#1f6f8b', '#e07a1f', '#b9c2cc'][j])
    for x, v in zip(xs, values):
        ax.text(x, v + .001, f'{v:.3f}', ha='center', fontsize=5.5)
ax.set_xticks(range(4))
ax.set_xticklabels(['인기순', 'Co-occurrence', 'Item-based CF', '군집별 Item CF'], fontsize=7)
ax.set_ylabel('Recall@20')
ax.legend(fontsize=7, frameon=False, ncol=3, loc='upper right')
ax.set_ylim(0, .068)
save('fig3_popularity_group.png')

# ---------------------------------------------------------------- 그림 4: 행동 조합별 NDCG@20
sig = read('track2_signals.csv')
sig = sig[(sig.split == 'test') & (sig.truth_rule == 'no_repurchase') &
          (sig.user_group == 'all_users')]
combos = ['buy', 'buy_cart', 'view_cart_buy', 'all']
models = [('cooccurrence', 'Co-occurrence', COLOR['cooc']), ('item_cf', 'Item-based CF', COLOR['icf']),
          ('cluster_item_cf', '군집별 Item CF', COLOR['cicf']), ('mf', 'MF', COLOR['mf'])]
fig, ax = plt.subplots(figsize=(4.7, 2.0))
for j, (m, name, color) in enumerate(models):
    values = [sig[(sig.model == m) & (sig.signal == s)]['NDCG@20'].iloc[0] for s in combos]
    ax.bar(np.arange(4) + (j - 1.5) * .2, values, width=.19, color=color, label=name)
ax.set_xticks(range(4))
ax.set_xticklabels(['buy\n(구매)', 'buy_cart\n(+장바구니)', 'view_cart_buy\n(+조회)', 'all\n(+제거 감점)'],
                   fontsize=7.5)
ax.set_ylabel('NDCG@20 (Test)')
ax.legend(ncol=4, fontsize=7, frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.17))
ax.set_ylim(0, .062)
save('fig4_behavior.png')
