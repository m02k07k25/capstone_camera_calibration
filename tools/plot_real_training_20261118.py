"""Plot training loss and camera-referenced validation metrics, without test data."""
from pathlib import Path
import json

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

WORK=Path(__file__).resolve().parents[1]
OUT=WORK/'outputs/real_multisession_20261117'


def plot_real_training(model_path=None, *, output_dir=OUT):
    if model_path is None:
        pending=json.loads((OUT/'real_training_results_pending_test.json').read_text())
        model_path=Path(pending['model'])
    checkpoint=torch.load(model_path,map_location='cpu',weights_only=True)
    rows=checkpoint['real_training_history'];baseline=checkpoint['baseline_validation']
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,axes=plt.subplots(1,2,figsize=(13,4.7),constrained_layout=True)
    epochs=[row['epoch'] for row in rows]
    axes[0].plot(epochs,[row['loss'] for row in rows],color='#3267a3')
    axes[0].set_title('학습 손실: 방향 + 자세 사전학습 유지',fontproperties=font)
    axes[0].set_ylabel('Training loss');axes[0].set_ylim(bottom=0)
    for key,label,color in (('arm_dir_deg','4 arm bone directions','#3267a3'),
                            ('arm_elev_deg','4 arm elevation angles','#d68a29'),
                            ('elbow_angle_deg','2 elbow flexion angles','#318668')):
        axes[1].plot([0,*epochs],[baseline[key],*[row['validation'][key] for row in rows]],label=label,color=color)
    best=checkpoint['best_epoch'];selected=baseline if best==0 else rows[best-1]['validation']
    axes[1].scatter([best],[selected['arm_dir_deg']],marker='*',s=90,color='#163b68',zorder=5,label=f'val-selected epoch {best}')
    axes[1].axhline(5,color='gray',ls=':',lw=1,label='5 deg reference')
    axes[1].set_title('검증 오차: 카메라 뼈 방향·각도 기준',fontproperties=font)
    axes[1].set_ylabel('Mean absolute angle error (deg)');axes[1].set_ylim(bottom=0);axes[1].legend(fontsize=8)
    for ax in axes:ax.set_xlabel('Real-data training epoch');ax.grid(alpha=.25)
    fig.suptitle('실측 데이터 학습·검증 — 동일 착용자, 세션 분리',fontproperties=font)
    fig.savefig(output_dir/'real_learning_curves.png',dpi=180)
    fig.savefig(output_dir/'real_learning_curves.pdf')
    plt.close(fig)


if __name__=='__main__':plot_real_training()
