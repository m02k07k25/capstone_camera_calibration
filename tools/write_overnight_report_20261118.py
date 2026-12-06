"""Summarize frozen evaluations without fitting, selecting, or scoring a model."""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import math


WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parents[1]
RUN = ROOT / 'outputs/overnight_20261118'
VIRTUAL = WORK / 'outputs/virtual_robust_20261118'
REAL = WORK / 'outputs/real_multisession_20261117'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    result = read(VIRTUAL / 'final_test_results.json')
    selection = read(VIRTUAL / 'final_selection.json')
    real = read(REAL / 'real_training_results.json')
    real_selection = read(REAL / 'real_final_selection.json')
    audit = read(REAL / 'preparation_quality_audit.json')
    leakage = read(VIRTUAL / 'leakage_audit.json')
    cache_audit = read(VIRTUAL / 'cache_pretraining_split_audit.json')
    scale_audit = read(REAL / 'sensor_full_scale_audit.json')
    assert (scale_audit['sessions'], scale_audit['nodes'], scale_audit['gyro_fs_dps'],
            scale_audit['accel_fs_g'], scale_audit['missing_scale_metadata']) == (42, 336, 1000, 8, 0)
    plan, state = read(RUN / 'queue.json'), read(RUN / 'queue_state.json')
    assert result['selection'] == selection
    assert set(result['conditions']) == {'hand_assumption', 'forearm_assumption'}
    assert real['test_evaluation_deferred'] is False
    assert real_selection['test_loaded_after_selection'] is True
    real_model = Path(real['model'])
    if not real_model.is_absolute():
        real_model = WORK / real_model
    assert sha(real_model) == real_selection['model_sha256']
    for name in ('group_overlap', 'file_overlap', 'source_or_content_cross_split_collisions'):
        assert not any(leakage[name].values()), name
    assert not leakage['dynamic_window_cross_split_collisions']
    for folds in cache_audit['conditions'].values():
        assert all(f['exact_pretraining_split_match'] and f['training_only_normalizer_matches']
                   and f['all_uncapped_windows_present'] for f in folds.values())

    lines = [
        '2026-11-18 야간 IMU 자세 학습 결과',
        f'보고서 생성: {datetime.now().astimezone().isoformat()}',
        '모델 선택은 검증 세트로 고정한 뒤 테스트했습니다. 아래 숫자는 테스트 오차입니다.',
        'best_clean은 clean 검증 최저값, best_robust는 clean·combined 검증 오차를 같은 비중으로 평균한 최저값으로 선택했습니다.',
        '',
        '가상 데이터: 어깨 2개·팔꿈치 2개·손목 2개, 총 6관절의 평균 SMPL 로컬 회전각 오차(도).',
        '각 관절의 3차원 회전행렬 사이 측지 각도를 프레임·관절에 걸쳐 평균합니다.',
        'clean은 합성 센서 입력, combined는 부착 방향 최대 10도·시간 변화 흔들림 최대 3도·센서 잡음을 추가한 조건입니다.',
        '출력 회전을 측정 센서 회전으로 바꾸지 않았으며, 모든 결과는 학습된 신경망 출력입니다.',
        '가상 실험의 epoch는 기존 400 epoch 모델 이후의 추가 학습 단계입니다. 단계가 바뀐 실험은 출발 모델도 함께 확인해야 합니다.',
        '학습 설정: TCN 채널 128, SGD(momentum 0.9, weight decay 0.0001), 학습률 0.001 고정.',
        '10도 증강 실험은 센서별 부착 회전 최대 10도·흔들림 최대 3도·관성 입력 잡음·공통 수평 회전을 학습에 추가했습니다.',
    ]
    labels = {'hand_assumption': '비교용: 손목 센서가 손과 함께 회전하는 가정',
              'forearm_assumption': '현재 착용에 적용: 손목 센서가 전완과 함께 회전하는 가정'}
    for name, label in labels.items():
        condition = result['conditions'][name]
        lines += ['', label]
        for key in ('baseline', 'best_clean', 'best_robust'):
            metrics = condition['models'][key]
            choice = selection['conditions'][name][key]
            clean, stress = metrics['clean'], metrics['combined']
            assert all(math.isfinite(metrics[s]['upper_rotation_deg'])
                       for s in selection['scenarios'])
            ci = clean['upper_cluster_bootstrap_95ci_deg']
            lines.append(f"  {key}: clean {clean['upper_rotation_deg']:.4f}°, combined {stress['upper_rotation_deg']:.4f}°; "
                         f"clean 95% 구간 [{ci[0]:.4f}, {ci[1]:.4f}]°")
            lines.append(f"    clean 어깨·팔꿈치 4관절 {clean['shoulder_elbow4_rotation_deg']:.4f}°, "
                         f"손목 2관절 {clean['wrist2_rotation_deg']:.4f}°; "
                         f"골반 중심 상지 MPJPE {clean['upper_mpjpe_mm']:.2f} mm")
            fast = clean['rotation_speed_strata']['faster_target_rotation']
            remaining = clean['rotation_speed_strata']['remaining_frames']
            if fast['frames'] and remaining['frames']:
                lines.append(f"    빠른 관절 회전 프레임({100*fast['fraction']:.2f}%): {fast['upper_rotation_deg']:.4f}°; "
                             f"나머지 프레임: {remaining['upper_rotation_deg']:.4f}°")
            lines.append(f"    선택 epoch {choice['epoch']}; 모델 파라미터 {condition['parameters'][key]:,}개")
            if 'completed_epochs' in choice:
                lines.append(f"    해당 단계 완료 epoch {choice['completed_epochs']}; "
                             f"계획 epoch 완료 여부 {choice['training_complete']}")
            lines.append(f"    모델: {condition['exports'][key]}")
        base = condition['models']['baseline']['clean']['upper_rotation_deg']
        best = condition['models']['best_clean']['clean']['upper_rotation_deg']
        lines.append(f'  기준 대비 clean 개선율 {(base-best)/base*100:.2f}%; 테스트 평균 점추정이 5도 이하인지 {best <= 5.0}')
        lines.append(f"  테스트 {condition['test_windows']:,}개 창, "
                     f"{condition['models']['best_clean']['clean']['source_groups']}개 source group")
    lines += [
        '',
        '사용자는 손등 위가 아니라 손목의 팔 바깥면(손등으로 이어지는 쪽)에 부착했다고 추가 설명했습니다.',
        '이 위치 설명을 현재 모델에서는 전완 끝 부착으로 분류합니다. 손 부착 조건은 비교용으로 보존하며, 현재 착용의 정확도로 해석하지 않습니다.',
        '현재 착용에 적용하는 가상 6관절 평균은 전완 부착 가정의 값입니다. 실제 데이터 추가 학습도 이미 전완 부착 가정으로 진행했습니다.',
        '어깨·팔꿈치 4관절 수치는 보조 지표이며, 주 지표 6관절을 대체하지 않습니다.',
        '손 부착 가정의 clean 평균은 4.95도이며 95% 구간은 3.85~5.89도입니다. 평균 점추정의 5도 기준과 개별 동작의 오차는 구분해야 합니다.',
        '빠른 회전은 6관절 중 최대 로컬 각속도가 0.5 rad/s를 넘는 프레임입니다. 나머지에는 느린 동작도 포함됩니다. 이 구분은 모델 선택에 쓰지 않았습니다.',
        'MPJPE는 가상 데이터의 알려진 골격 길이를 사용하며 실제 개인의 위치 오차를 보장하지 않습니다.',
        '',
        '실제 수집 데이터: 카메라 기준 팔 뼈 방향·높이각·팔꿈치 각도 오차(도).',
        '이 지표는 위의 SMPL 전체 로컬 회전 오차와 서로 다릅니다. 손목 비틀림·쇄골 회전의 정답을 제공하지 않습니다.',
    ]
    for key, label in (('zero_shot_test', '가상 학습 모델 그대로'), ('fine_tuned_test', '실제 데이터 추가 학습')):
        value = real[key]
        for metric in ('arm_dir_deg', 'arm_elev_deg', 'elbow_angle_deg'):
            assert math.isfinite(value[metric])
        lines.append(f"  {label}: 팔 방향 {value['arm_dir_deg']:.4f}°, "
                     f"높이각 {value['arm_elev_deg']:.4f}°, 팔꿈치 각도 {value['elbow_angle_deg']:.4f}°")
    assert real['zero_shot_test']['valid_arm_frame_counts'] == real['fine_tuned_test']['valid_arm_frame_counts']
    lines.append('  테스트의 유효 카메라 정답 프레임 수(왼상완/왼전완/오른상완/오른전완): '+
                 '/'.join(str(n) for n in real['fine_tuned_test']['valid_arm_frame_counts']))
    lines.append('  가림·낮은 신뢰도·큰 재투영 오차가 있는 카메라 정답은 마스킹했고, 기존 모델과 추가 학습 모델을 같은 유효 프레임에서 비교했습니다.')
    lines += [f"  학습 {real['epochs']} epoch, 검증으로 선택한 epoch {real['best_epoch']}; 파라미터 {real['parameters']:,}개",
              '  실제 데이터 추가 학습에는 보정 후 남는 부착 오차를 위해 회전 최대 3도·흔들림 최대 1도·관성 잡음을 적용했습니다.',
              f"  학습/검증/테스트 창 {real['train_windows']}/{real['validation_windows']}/{real['test_windows']}",
              '  실제 데이터는 epoch당 19배치, 가상 데이터는 epoch당 521배치입니다(배치 크기 32). epoch 수만으로 학습량을 비교하지 않습니다.',
              f'  선택 모델: {real_model}', '',
              '같은 사람·같은 부착 상태의 42세션을 세션 단위 28/7/7로 분리했습니다. 다른 사람에 대한 성능은 확인하지 않았습니다.']
    for name, item in audit['split_summary'].items():
        lines.append(f"  {name}: 원본 {item['total_frames']/50/60:.3f}분 중 "
                     f"유효 IMU {item['unique_usable_input_minutes']:.3f}분 ({100*item['usable_input_fraction']:.2f}%)")
    lines += [
        '100521 세션은 골반·가슴 방향이 크게 불일치한 시점 이후를 제외하여 약 10.4초만 사용했습니다.',
        '짧은 패킷 공백(최대 0.06초)은 보간하고 긴 공백·신뢰할 수 없는 구간은 제외했습니다.',
        '1~5초 유효 조각은 마지막 입력을 반복해 길이를 맞추되 추가 프레임은 학습·평가 정답에서 마스킹했습니다.',
        '짧은 조각 사이를 연결해 하나의 정상 동작으로 만들지 않았습니다. 원본 파일은 보존했습니다.',
        '42세션·336개 센서 메타데이터의 측정 범위는 모두 자이로 ±1000 dps·가속도 ±8 g이며, 해당 범위로 단위를 변환했습니다.',
        '',
        '가상 데이터 구성과 누수 점검',
        '원본 4,311동작, 약 23.136시간; 최소 길이를 만족하는 4,244동작을 상한 없이 사용했습니다.',
        '학습/검증/테스트 2,648/677/919동작, source group 191/39/39개입니다.',
        '50Hz·5초 창, 학습 stride 125프레임(50% overlap), 검증·테스트 stride 250프레임입니다.',
        '학습/검증/테스트 창 16,665/2,640/2,639개입니다. overlap은 원본의 고유 시간을 늘리지 않습니다.',
        '센서 가정 두 개는 같은 동작의 별도 합성 버전이며 데이터 시간이 두 배가 된 것은 아닙니다.',
        '원래 사전학습과 동일한 분할을 유지했습니다. 파일·그룹·정확한/반올림 회전 해시·동적 창의 분할 간 충돌은 검출되지 않았습니다.',
        '정규화와 공통 센서 부착·카메라 좌표 보정은 학습 데이터만으로 계산했습니다.',
        '동일 인물의 다른 이름이나 유사/시간 변형 동작까지 없음을 증명하는 점검은 아닙니다.',
        '기존 테스트 세트는 과거 실험에서 이미 조회됐으므로 새로운 독립 벤치마크라고 주장하지 않습니다.',
        '',
        '실험 비교의 범위',
        '03 clean과 04 rot10/wobble3의 첫 200 epoch는 같은 기존 400 epoch 모델에서 시작했습니다.',
        '08 hand 연장은 04의 가중치·옵티마이저·기록을 이어 추가 학습량을 400 epoch까지 늘렸습니다.',
        '09 forearm observed는 06의 선택 모델에서 시작해 학습 손실을 변경한 별도 200 epoch 단계입니다.',
        '10 forearm relative init은 06과 같은 출발 모델·데이터·증강·200 epoch를 사용하고 센서 관계 분기의 초기화만 바꿨습니다.',
        '05 rot5/wobble2는 03의 학습된 모델에서 시작한 단계적 증강 실험입니다. 증강 크기만 바꾼 독립 비교로 해석하지 않습니다.',
        '200/400/800/1600 real 단계는 같은 원래 가상 모델의 교사 예측과 같은 실제 데이터 분할을 유지했습니다.',
        '실제 데이터 200→400 전환은 이전 체크포인트에 dropout/yaw RNG가 없어 재시드했고, 이후 전환은 RNG·옵티마이저 상태를 이어받았습니다.',
        '정해진 epoch 완료는 수렴의 증명이 아닙니다. 일부 곡선은 말기에도 개선됐으며, 이번 결과는 오전 10시 마감 안에서 얻은 성능입니다.',
        '',
    ]
    clean_history = WORK/'outputs/models/03_virtual_geometry_20261118.history.json'
    aug_history = WORK/'outputs/models/04_virtual_rot10_wobble3_20261118.history.json'
    if clean_history.exists() and aug_history.exists():
        a = {r['epoch']: r for r in read(clean_history)}
        b = {r['epoch']: r for r in read(aug_history)}
        epoch = max(a.keys() & b.keys())
        lines.append(f'같은 {epoch} epoch의 검증 비교(가상 손 부착 가정, 테스트 결과와 구분)')
        for label, row in (('증강 없음', a[epoch]), ('rot10/wobble3/noise/yaw', b[epoch])):
            lines.append(f"  {label}: clean {row['clean']['upper_rotation_deg']:.4f}°, "
                         f"combined {row['perturbed']['upper_rotation_deg']:.4f}°")
        lines += ['한 seed의 비교 결과이며 학습 증강 외 다른 조건은 동일하게 유지했습니다.', '']
    lines.append('검증으로 고정한 가상 모델 후보(아래는 테스트 수치와 구분)')
    for name, label in labels.items():
        lines.append('  '+label)
        seen = set()
        for candidate in selection['conditions'][name]['candidates']:
            identity = (candidate['path'], candidate['epoch'])
            if identity in seen:
                continue
            seen.add(identity)
            stress = 2*candidate['score']-candidate['clean']
            lines.append(f"    {Path(candidate['path']).name}, epoch {candidate['epoch']}: "
                         f"clean {candidate['clean']:.4f}°, combined {stress:.4f}°, 균형 점수 {candidate['score']:.4f}")
    lines += ['', '실험 실행 기록']
    for job in plan['jobs']:
        item = state['finished'].get(job['id'])
        if item is None:
            status = '이번 마감 내 미실행'
        elif item.get('stopped_for_finalization'):
            status = '09:40 평가 전환으로 중단, 저장된 epoch만 비교에 사용'
        else:
            status = f"종료 코드 {item['returncode']}"
        lines.append(f"  {job['id']}: {status}")
    lines += ['', '사용 파일',
              f"  가상 학습 곡선: {VIRTUAL/'learning_curves.png'}",
              f"  가상 테스트 비교: {VIRTUAL/'test_comparison.png'}",
              f"  실제 학습 곡선: {REAL/'real_learning_curves.png'}",
              f"  사전 보정 안내: {RUN/'calibration_guide_ko.txt'}",
              f"  상세 가상 결과: {VIRTUAL/'final_test_results.json'}",
              f"  상세 실제 결과: {REAL/'real_training_results.json'}"]
    required = [VIRTUAL/'learning_curves.png', VIRTUAL/'test_comparison.png',
                REAL/'real_learning_curves.png', RUN/'calibration_guide_ko.txt']
    assert all(p.is_file() and p.stat().st_size > 0 for p in required)
    report = RUN/'final_report_ko.txt'
    report.write_text('\n'.join(lines)+'\n')
    evidence = {str(p): sha(p) for p in [VIRTUAL/'final_test_results.json',
                VIRTUAL/'final_selection.json', REAL/'real_training_results.json',
                REAL/'real_final_selection.json', VIRTUAL/'leakage_audit.json',
                VIRTUAL/'cache_pretraining_split_audit.json', REAL/'preparation_quality_audit.json',
                REAL/'sensor_full_scale_audit.json', report, *required]}
    (RUN/'final_report_sources.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
