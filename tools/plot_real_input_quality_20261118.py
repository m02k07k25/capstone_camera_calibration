"""Plot initial-still detection and the gross pelvis mount/reference failure."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

WORK=Path(__file__).resolve().parents[1];sys.path.insert(0,str(WORK))
OUT=WORK/'outputs/real_multisession_20261117'


def main():
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,axes=plt.subplots(3,1,figsize=(13,9),constrained_layout=True)
    with np.load(OUT/'streams'/'session_20261116T110721_174063Z.npz') as d:
        t=d['n1_time'];speed=np.linalg.norm(d['n1_gyro'],axis=1);start,end=d['static_window']
        axes[0].plot(t,speed,label='wrist angular speed after static bias correction')
        axes[0].axvspan(.2,1.5,color='red',alpha=.12,label='old fixed static assumption')
        axes[0].axvspan(start,end,color='green',alpha=.2,label='detected still interval')
        axes[0].set_xlim(-1.6,2.5);axes[0].set_ylabel('rad/s');axes[0].legend(fontsize=8)
        axes[0].set_title('초기 동작을 자이로 영점으로 잘못 쓰지 않도록 정지 구간 검출',fontproperties=font)
    problem='session_20261116T100521_044328Z.npz'
    source=OUT/'prepared'/problem
    if not source.exists():source=OUT/'pilot_v3/prepared'/problem
    with np.load(source) as d:
        t=d['time_s'];ori=d['sensor_orientations'];rel=ori[:,6].transpose(0,2,1)@ori[:,7]
        angle=np.degrees(Rotation.from_matrix(rel).magnitude())
        axes[1].plot(t,angle,label='pelvis-chest relative orientation from IMUs')
        axes[1].axhline(120,color='red',ls='--',label='gross-inconsistency threshold')
        axes[1].set_xlim(0,60);axes[1].set_ylim(0,190);axes[1].set_ylabel('deg');axes[1].legend(fontsize=8)
        axes[1].set_title('세 번째 세션: 골반 센서 방향 이탈 의심 구간',fontproperties=font)
        axes[2].imshow(d['input_valid'].T,aspect='auto',origin='lower',extent=(t[0],t[-1],-.5,7.5),
            cmap='RdYlGn',vmin=0,vmax=1,interpolation='nearest')
        axes[2].set_yticks(range(8),['3 upper L','2 forearm L','1 wrist L','6 upper R','5 forearm R','4 wrist R','7 pelvis','8 chest'])
        axes[2].set_xlim(0,60);axes[2].set_xlabel('Seconds since recording start')
        axes[2].set_title('방향 기준이 크게 이탈하면 다음 보정 전까지 제외 — 앞쪽 정상 구간은 유지',fontproperties=font)
    fig.savefig(OUT/'input_quality_diagnostics.png',dpi=180);fig.savefig(OUT/'input_quality_diagnostics.pdf');plt.close(fig)


if __name__=='__main__':main()
