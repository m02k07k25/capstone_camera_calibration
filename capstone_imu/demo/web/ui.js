'use strict';
const $ = (id) => document.getElementById(id);
const roles = ['expert', 'user'];
const modes = {
    imu: ['IMU 8개 · 카메라 없이 기록', '3D 자세 추정'],
    mono: ['카메라 1대 · 같은 위치와 방향에서 촬영', '화면상의 2D 각도'],
    stereo: ['카메라 2대 · 스테레오 보정 필요', '3D 관절 각도'],
};
const modeNames = {imu:'IMU', mono:'카메라 1대', stereo:'카메라 2대'};
let mode = 'imu', view = 'imu', state = {clips:{}}, activeJoint = null;
let busy = false, revision = -1, importRole = null, playbackFrame = null, beginTime;
let jobMode = null, collectionStopping = false;
let collectionState = null;
let sessionFolders = new Map();
let importEntries = [];
let playbackRate = Number($('playback-rate').value);
let matchedPlayback = false;
const displayLegLength = .65; // In torso-length units below the fixed hips.
let poseBounds = {side:1.35, top:-1.7, bottom:displayLegLength};
let savedLists = [], listSessions = new Map();
let listDraft = {id:'', entries:[], dirty:false};
let listSaving = false;

async function api(path, value) {
    const options = value === undefined ? {} :
        {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(value)};
    const response = await fetch(path, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || '요청을 처리하지 못했습니다.');
    return result;
}

function setStatus(message, error = false, canCancel = false) {
    $('status').hidden = !message;
    $('status').classList.toggle('error',error);
    $('status-text').textContent = message;
    $('cancel').hidden = !canCancel;
    $('cancel').disabled = false;
}

function canMatchPlayback() {
    return state.result?.rows.some(row => row.mean !== undefined);
}

function buttons() {
    document.querySelectorAll('[data-mode]').forEach((button) => {
        button.disabled = busy && !(jobMode === 'collect' && button.dataset.mode === 'collect');
        button.setAttribute('aria-pressed',String(button.dataset.mode === view));
    });
    document.querySelectorAll('.record').forEach((button) => {
        const role = button.dataset.live || button.dataset.import;
        button.disabled = busy || (role === 'user' && !state.clips.expert);
    });
    const collecting = jobMode === 'collect' && view === 'collect';
    const checking = collecting && ['checking','ready'].includes(collectionState?.phase);
    $('play').disabled = $('scrub').disabled = $('playback-rate').disabled = (busy && !collecting) || !state.clips.expert;
    $('comparison-controls').hidden = view === 'collect' || !canMatchPlayback();
    $('match-playback').disabled = busy;
    $('feedback-panel').hidden = view === 'collect' || busy;
    $('collect-connect').disabled = busy;
    $('collect-start').disabled = !busy || !checking || collectionState.phase !== 'ready' || collectionStopping;
    $('collect-duration').disabled = busy && !checking;
    $('collect-stop').disabled = !busy || !collecting || collectionStopping;
    $('collect-stop').textContent = checking ? '연결 해제' : '수집 종료';
    const active = state.active_list;
    $('active-list').hidden = !active;
    $('active-list-label').textContent = active ? active.name+' · '+(active.index+1)+'/'+active.count : '';
    $('list-previous').disabled = busy || !active || active.index === 0;
    $('list-next').disabled = busy || !active || active.index+1 >= active.count;
}

function timelineDuration() {
    const user = state.clips.user?.duration_s || 0;
    return matchedPlayback ? user : Math.max(state.clips.expert?.duration_s || 0,user);
}

function playbackIndex(role, position) {
    const clip = state.clips[role];
    if (!clip) return position;
    if (matchedPlayback) return role === 'expert' ? state.result.expert_frames[position] : position;
    return Math.min(120,Math.round(position * timelineDuration() / clip.duration_s));
}

function updatePoseBounds() {
    const bounds = {side:1.35, top:-1.7, bottom:displayLegLength};
    for (const role of view === 'collect' ? ['expert'] : roles) {
        for (const frame of state.clips[role]?.frames || []) {
            for (const point of frame) {
                if (!point) continue;
                bounds.side = Math.max(bounds.side,Math.abs(point[0]));
                bounds.top = Math.min(bounds.top,point[1]);
                bounds.bottom = Math.max(bounds.bottom,point[1]);
            }
        }
    }
    poseBounds = bounds;
}

function strokeBone(ctx, from, to) {
    if (!from || !to) return;
    ctx.beginPath();
    ctx.moveTo(...from);
    ctx.lineTo(...to);
    ctx.stroke();
}

function jointDot(ctx, point, radius) {
    if (!point) return;
    ctx.beginPath();
    ctx.arc(...point,radius,0,2*Math.PI);
    ctx.fill();
}

function drawTorso(ctx, points, role, scale) {
    const left = points[0], right = points[3];
    const [leftHip, rightHip, head] = points.slice(6);
    const pelvis = leftHip && rightHip && [(leftHip[0]+rightHip[0])/2,(leftHip[1]+rightHip[1])/2];
    const shoulder = left || right;
    const chest = shoulder && [left && right ? (left[0]+right[0])/2 : (head || pelvis || shoulder)[0], shoulder[1]];
    const midTorso = chest && pelvis && [(chest[0]+pelvis[0])/2, (chest[1]+pelvis[1])/2];
    ctx.save();
    ctx.strokeStyle = ctx.fillStyle = role === 'expert' ? '#138447' : '#285abd';
    ctx.globalAlpha = .48;
    ctx.lineWidth = role === 'expert' ? 4 : 2;
    ctx.lineCap = 'round';
    strokeBone(ctx, head, chest);
    strokeBone(ctx, left, chest);
    strokeBone(ctx, right, chest);
    strokeBone(ctx, chest, pelvis);
    strokeBone(ctx, leftHip, rightHip);
    for (const hip of [leftHip, rightHip]) {
        if (!hip) continue;
        const legEnd = [hip[0], hip[1] + displayLegLength * scale];
        strokeBone(ctx, hip, legEnd);
        jointDot(ctx, legEnd, ctx.lineWidth);
    }
    for (const point of [chest, midTorso, pelvis, leftHip, rightHip]) jointDot(ctx, point, ctx.lineWidth);
    jointDot(ctx, head, role === 'expert' ? 7 : 4);
    ctx.restore();
}

function drawArms(ctx, points, role) {
    const isExpert = role === 'expert';
    ctx.save();
    ctx.strokeStyle = ctx.fillStyle = isExpert ? '#138447' : '#285abd';
    ctx.lineWidth = isExpert ? 6 : 3;
    ctx.lineCap = 'round';
    for (const shoulder of [0,3]) {
        strokeBone(ctx, points[shoulder], points[shoulder+1]);
        strokeBone(ctx, points[shoulder+1], points[shoulder+2]);
    }
    const radius = isExpert ? 6 : 3.5;
    for (const point of points.slice(0,6)) jointDot(ctx, point, radius);
    if (points[activeJoint]) {
        ctx.strokeStyle = '#d15c37';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(...points[activeJoint],radius+4,0,2*Math.PI);
        ctx.stroke();
    }
    ctx.restore();
}

function draw() {
    const canvas = $('pose-canvas');
    const {width,height} = canvas.getBoundingClientRect();
    const dpi = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width*dpi) || canvas.height !== Math.round(height*dpi)) {
        canvas.width = Math.round(width*dpi);
        canvas.height = Math.round(height*dpi);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpi,0,0,dpi,0,0);
    ctx.clearRect(0,0,width,height);
    const position = Number($('scrub').value);
    const scale = Math.min(height*.84/(poseBounds.bottom-poseBounds.top),width*.84/(2*poseBounds.side));
    const centerY = (height-scale*(poseBounds.top+poseBounds.bottom))/2;
    const hasPreview = roles.some(role => !$(role+'-preview').hidden);
    const poses = [];
    for (const role of roles) {
        const clip = state.clips[role];
        const visible = role === 'expert' || view !== 'collect';
        const index = playbackIndex(role,position);
        const frame = visible && clip?.frames[index];
        if (frame) {
            const points = frame.map(p => p && [width*.5+p[0]*scale,centerY+p[1]*scale]);
            poses.push({points, role});
        }
        const notice = $(role+'-empty');
        const interpolated = frame && clip.interpolated_frames?.[index];
        const held = frame && clip.held_frames?.[index];
        const incomplete = frame && mode !== 'imu' && frame.slice(0,8).some(point => !point);
        notice.hidden = hasPreview || !frame || (!interpolated && !held && !incomplete && frame.some(Boolean));
        const roleName = role === 'expert' ? '전문가' : '사용자';
        const gapName = mode === 'imu' ? 'IMU 누락' : '관절 누락';
        notice.textContent = roleName+' · '+(interpolated ? gapName+' · 보간 표시'
            : held ? gapName+' · 유효 자세 유지' : frame && frame.some(Boolean) ? '일부 관절 미검출' : '이 구간의 자세 데이터 없음');
    }
    for (const pose of poses) drawTorso(ctx, pose.points, pose.role, scale);
    for (const pose of poses) drawArms(ctx, pose.points, pose.role);
    $('pose-empty').hidden = poses.length > 0 || hasPreview;
}

function seek(value) {
    $('scrub').value = value;
    const elapsed = (value/120*timelineDuration()).toFixed(1)+'초';
    $('progress').textContent = elapsed;
    $('scrub').setAttribute('aria-valuetext',elapsed);
    draw();
    const expertTime = matchedPlayback &&
        (playbackIndex('expert',value) / 120 * state.clips.expert.duration_s).toFixed(1)+'초';
    $('comparison-note').textContent = matchedPlayback ? '전문가 '+expertTime+' · 사용자 '+elapsed
        : '각 기록의 원래 시간에 맞춰 재생합니다.';
}

function setPlaybackMode(enabled) {
    matchedPlayback = enabled;
    const button = $('match-playback');
    button.setAttribute('aria-pressed',String(enabled));
    button.textContent = enabled ? '원본 속도로 보기' : '동작 속도 맞추기';
}

function setMatchedPlayback(enabled, userFrame = playbackIndex('user',Number($('scrub').value))) {
    if (!canMatchPlayback()) return;
    stopPlayback();
    setPlaybackMode(enabled);
    const position = enabled ? userFrame : Math.round(userFrame * state.clips.user.duration_s / timelineDuration());
    seek(position);
}

function node(tag, content, className) {
    const child = document.createElement(tag);
    child.textContent = content;
    if (className) child.className = className;
    return child;
}

function reviewTime(seconds) {
    const tenths = Math.round(seconds*10);
    const minutes = Math.floor(tenths/600);
    return minutes+':'+(tenths%600/10).toFixed(1).padStart(4,'0');
}

function feedback() {
    const container = $('feedback');
    const result = state.result;
    const entries = result?.review || [];
    const hasComparison = canMatchPlayback();
    $('feedback-empty').hidden = Boolean(entries.length);
    $('feedback-empty').textContent = state.warning || (hasComparison ? '기준을 넘는 자세 차이가 이어진 구간이 없습니다.'
        : result ? '리뷰를 만들 수 있는 자세 데이터가 부족합니다.' : '사용자 동작 분석이 끝나면 리뷰를 표시합니다.');
    $('review-note').hidden = !entries.length;
    container.replaceChildren(...entries.map(entry => {
        const item = node('li','');
        const button = node('button','','review-item');
        button.type = 'button';
        button.append(node('span',reviewTime(entry.start_s)+'–'+reviewTime(entry.end_s),'review-time'),
            node('strong',entry.name),node('span',entry.instruction));
        button.addEventListener('click', () => {
            if (busy) return;
            activeJoint = entry.landmark;
            setMatchedPlayback(true,entry.frame);
        });
        item.append(button);
        return item;
    }));
}

function stopPlayback() {
    if (playbackFrame !== null) cancelAnimationFrame(playbackFrame);
    playbackFrame = null;
    $('play').textContent = '▶ 재생';
    $('play').setAttribute('aria-label','동작 재생');
}

function updateListSessionOptions() {
    const folder = sessionFolders.get($('list-session-folder').value);
    const session = $('list-session');
    session.replaceChildren(...(folder?.entries || []).map(entry => new Option(entry.name, entry.id)));
    if (!folder) session.add(new Option('사용 가능한 세션 없음', ''));
    session.disabled = $('list-add').disabled = !folder;
}

function showListSessionFolders(entries) {
    const folders = $('list-session-folder');
    const previous = folders.value;
    sessionFolders = new Map();
    for (const entry of entries) {
        const id = entry.source+':'+entry.folder;
        if (!sessionFolders.has(id)) {
            sessionFolders.set(id, {label:entry.folder_label, entries:[]});
        }
        sessionFolders.get(id).entries.push(entry);
    }
    const sorted = [...sessionFolders].sort((a,b) => a[1].label.localeCompare(b[1].label,'ko',{numeric:true}));
    folders.replaceChildren(...sorted.map(([id, folder]) => new Option(folder.label, id)));
    if (sessionFolders.has(previous)) folders.value = previous;
    if (!entries.length) folders.add(new Option('사용 가능한 폴더 없음', ''));
    folders.disabled = !entries.length;
    updateListSessionOptions();
}

function playbackDurationMs() {
    return timelineDuration()*1000/playbackRate;
}

function play(timestamp) {
    const duration = playbackDurationMs();
    const progress = (Math.max(0,timestamp-beginTime)%duration)/duration;
    const frame = Math.round(progress*120);
    if (frame !== Number($('scrub').value)) seek(frame);
    playbackFrame = requestAnimationFrame(play);
}

function startPlayback() {
    if (!state.clips.expert || playbackFrame !== null) return;
    const frame = Number($('scrub').value);
    beginTime = performance.now() - (frame===120 ? 0 : frame/120*playbackDurationMs());
    $('play').textContent = 'Ⅱ 일시 정지';
    $('play').setAttribute('aria-label','일시 정지');
    playbackFrame = requestAnimationFrame(play);
}

async function refresh(autoplay = true) {
    const requested = mode;
    const updated = await api('/api/state?mode='+requested);
    if (requested!==mode) return;
    state = updated;
    updatePoseBounds();
    setPlaybackMode(view !== 'collect' && Boolean(canMatchPlayback()));
    roles.forEach(role => {
        const clip = state.clips[role];
        const info = $(role+'-info');
        const length = clip ? '불러온 '+clip.selected_duration_s.toFixed(1)+'초' : '';
        info.textContent = clip ? [length, state.aligned ? '비교 '+clip.duration_s.toFixed(1)+'초' : '', clip.saved_name].filter(Boolean).join(' · ') :
            (role==='expert' ? '기준 동작' : '따라 한 동작');
        const range = values => values.map(value => value.toFixed(1)).join('–')+'초';
        info.title = clip ? [clip.saved_name, '불러온 구간 '+range(clip.selected_range_s),
            state.aligned ? '비교 구간 '+range(clip.replay_range_s) : ''].filter(Boolean).join(' · ') : '';
    });
    activeJoint = null;
    stopPlayback(); seek(0); feedback(); buttons();
    if (autoplay && (!busy || (view === 'collect' && jobMode === 'collect'))) startPlayback();
}

function renderCollection(collection) {
    collectionState = collection;
    const phases = {idle:'대기', checking:'연결 확인 중', ready:'수집 준비 완료', starting:'수집 준비 중',
        opening:'장치 연결 중', warmup:'동기화 대기', recording:'수집 중',
        imu_failure:'수신 중단', cancelled:'수집 취소', failed:'수집 중단', complete:'저장 완료'};
    const checking = ['checking','ready'].includes(collection.phase);
    $('collect-phase').textContent = collectionStopping ? (checking ? '해제 중' : '저장 중') : phases[collection.phase];
    for (const [index, camera] of ['a','b'].entries()) {
        const ready = collection.cameras?.[index];
        $('collect-camera-'+camera).textContent = ready == null ? '—' : (ready ? '확인됨' : '미확인');
    }
    const nodes = collection.missing_nodes;
    $('collect-nodes').textContent = nodes === null ? '—' : (nodes.length ? nodes.join(', ')+'번' : '없음');
    $('collect-nodes').classList.toggle('missing',Boolean(nodes?.length));
    const calibration = collection.calibration;
    const timestamp = calibration?.created_utc ? new Date(calibration.created_utc) : null;
    $('collect-calibration').textContent = !calibration ? '—' : !calibration.valid ? '확인 필요'
        : timestamp && Number.isFinite(timestamp.getTime()) ? timestamp.toLocaleString() : '적용됨';
    const issue = $('collect-issue');
    issue.textContent = [calibration?.error, collection.device_error].filter(Boolean).join(' · ');
    issue.hidden = !issue.textContent;
    const session = $('collect-session');
    session.hidden = !collection.session || ['opening','warmup','recording'].includes(collection.phase);
    session.textContent = collection.session ? '세션 '+collection.session : '';
}

function showView() {
    const collecting = view === 'collect';
    if (collecting && matchedPlayback) {
        const wasPlaying = playbackFrame !== null;
        setMatchedPlayback(false);
        if (wasPlaying) startPlayback();
    }
    $('page-title').textContent = collecting ? '데이터 수집' : '동작 비교';
    $('page-intro').hidden = collecting;
    $('mode-note').textContent = collecting ? '카메라 2대 · IMU 8개 동시 수집' : modes[view][0];
    $('mode-measure').textContent = collecting ? '' : modes[view][1];
    $('user-take').hidden = $('feedback-panel').hidden = $('record-expert-button').hidden = collecting;
    $('collect-take').hidden = !collecting;
    updatePoseBounds();
    draw();
}

function updateListButtons() {
    $('list-save').disabled = listSaving || !listDraft.entries.length || !$('list-name').value.trim();
    $('list-load').disabled = listSaving || !listDraft.id || listDraft.dirty;
}

function showListEntries() {
    $('list-items').replaceChildren(...listDraft.entries.map((entry, index) => {
        const item = node('li','');
        const row = node('div','','list-entry');
        const session = listSessions.get(entry.session);
        const name = session?.name || entry.session.split('/').at(-1).split(':').at(-1);
        const title = node('span',name+' · '+entry.start+'–'+entry.end+'초');
        title.title = (session?.folder_label || entry.session)+' / '+name;
        const actions = node('div','','list-entry-actions');
        for (const [text, label, offset] of [['↑','위로',-1],['↓','아래로',1],['삭제','제거',0]]) {
            const button = node('button',text,'subtle');
            button.type = 'button';
            button.setAttribute('aria-label',(index+1)+'번 구간 '+label);
            const next = index+offset;
            button.disabled = next<0 || next>=listDraft.entries.length;
            button.addEventListener('click', () => {
                const [moved] = listDraft.entries.splice(index,1);
                if (offset) listDraft.entries.splice(next,0,moved);
                listDraft.dirty = true;
                $('list-status').textContent = '';
                showListEntries();
            });
            actions.append(button);
        }
        row.append(title,actions);
        item.append(row);
        return item;
    }));
    updateListButtons();
}

function editList(id) {
    const saved = savedLists.find(item => item.id === id);
    listDraft = {id:saved?.id || '', entries:[...(saved?.entries || [])], dirty:false};
    $('list-name').value = saved?.name || '';
    $('list-status').textContent = '';
    showListEntries();
}

function showSavedLists(selected) {
    $('list-picker').replaceChildren(new Option('새 리스트',''),
        ...savedLists.map(item => new Option(item.name,item.id)));
    $('list-picker').value = selected;
    editList($('list-picker').value);
}

function loadListItem(id, index) {
    launch({mode,role:'expert',source:'list',list_id:id,item_index:index});
}

async function launch(body) {
    jobMode = body.mode;
    busy = true; buttons(); stopPlayback(); setStatus('기록을 준비 중입니다.');
    try {
        await api('/api/start',body);
    } catch (err) {
        busy = false; buttons(); setStatus(err.message,true);
    }
}

async function poll() {
    try {
        const job = await api('/api/status');
        const initial = revision < 0;
        if (initial && job.running && job.mode === 'collect') {
            view = 'collect';
            showView();
        }
        if (job.running && !busy && !(job.mode === 'collect' && view === 'collect')) stopPlayback();
        busy = job.running;
        jobMode = job.mode;
        if (!busy) collectionStopping = false;
        renderCollection(job.collection);
        buttons();
        roles.forEach(role => {
            const image = $(role+'-preview');
            const newImage = busy && job.mode===mode && job.role===role && job.preview;
            const visible = Boolean(newImage);
            if (visible) image.src = 'data:image/jpeg;base64,'+job.preview;
            if (visible === image.hidden) {
                image.hidden = !visible;
                if (!visible) image.removeAttribute('src');
                draw();
            }
        });
        if (busy && job.mode === 'collect') {
            setStatus('');
            if (initial) {
                revision = job.revision;
                await refresh();
            }
        }
        else if (busy) setStatus(job.message,false,true);
        else if (revision!==job.revision) {
            revision = job.revision;
            setStatus(job.message,Boolean(job.error));
            if (initial || job.mode !== 'collect') await refresh(!job.error);
        }
    } catch (err) {
        setStatus(err.message,true);
    } finally {
        window.setTimeout(poll,500);
    }
}

document.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', async () => {
    const requested = button.dataset.mode;
    if (view===requested) return;
    view = requested;
    setStatus('');
    showView();
    if (view === 'collect' || view === mode) {
        buttons();
        return;
    }
    stopPlayback();
    mode = view;
    state = {clips:{}};
    matchedPlayback = false;
    updatePoseBounds();
    draw();
    buttons();
    try { await refresh(); } catch (err) { setStatus(err.message,true); }
}));
document.querySelectorAll('[data-live]').forEach(button => button.addEventListener('click', () => {
    if (button.dataset.live === 'expert') {
        $('expert-name').value = '';
        $('record-expert').showModal();
    } else {
        launch({mode,role:'user',source:'live'});
    }
}));
$('close-record-expert').addEventListener('click', () => $('record-expert').close());
$('record-expert-form').addEventListener('submit', event => {
    event.preventDefault();
    $('record-expert').close();
    launch({mode,role:'expert',source:'live',save_name:$('expert-name').value.trim()});
});
function importFolderKey() {
    return 'motion-demo:session-folder:'+mode+':'+importRole;
}

function sessionGroup(session) {
    const [root, motion] = session.folder.split('/');
    if (session.source === 'collected' && root === 'train_data' && motion) {
        return {key:'collected:train_data/'+motion, label:motion.replaceAll('_',' ')};
    }
    return {key:session.source+':'+session.folder, label:session.folder_label};
}

function updateImportEntry() {
    const entry = importEntries.find(item => item.value === $('session').value);
    const raw = entry?.kind === 'session';
    const savingExpert = raw && importRole === 'expert';
    $('import-session-fields').hidden = $('import-session-fields').disabled = !raw;
    $('import-expert-name-label').hidden = $('import-expert-name').disabled = !savingExpert;
    $('import-submit').disabled = !entry;
}

function updateImportOptions() {
    const folder = $('session-folder').value;
    const entries = importEntries.filter(entry => !folder || entry.group.key === folder);
    const options = entries.map(entry => new Option(entry.label,entry.value));
    $('session').replaceChildren(...(options.length ? options : [new Option('불러올 기록 없음','')]));
    $('session').disabled = !options.length;
    updateImportEntry();
}

document.querySelectorAll('[data-import]').forEach(button => button.addEventListener('click', async () => {
    const role = button.dataset.import, requested = view, inputMode = mode;
    const inputs = requested === 'collect' ? Object.keys(modes) : [inputMode];
    try {
        const [sessions, archive] = await Promise.allSettled([
            api('/api/sessions?mode='+inputMode),
            Promise.all(inputs.map(async input => {
                const records = await api('/api/'+(role === 'expert' ? 'experts' : 'users')+'?mode='+input);
                return records.map(record => ({...record,input}));
            }))
        ]);
        if (requested !== view || inputMode !== mode || busy || $('import').open) return;
        if (sessions.status === 'rejected' && archive.status === 'rejected') throw sessions.reason;

        importRole = role;
        $('import-title').textContent = (role === 'expert' ? '전문가' : '사용자')+' 불러오기';
        const raw = sessions.value || [];
        const records = (archive.value || []).flat().sort((a,b) => b.saved_at-a.saved_at);
        const byName = new Map();
        for (const session of raw) byName.set(session.name,byName.has(session.name) ? null : session);
        const savedLabels = new Set(records.filter(record => record.input === inputMode).map(record => record.label));
        importEntries = records.map(record => {
            const original = record.input === inputMode && byName.get(record.label);
            const group = original ? sessionGroup(original) : {key:'archive',label:'보관함'};
            const prefix = inputs.length > 1 ? modeNames[record.input]+' · ' : '';
            const time = new Date(record.saved_at*1000).toLocaleString();
            return {kind:'archive',value:'archive:'+record.input+':'+record.id,group,
                label:prefix+record.name+' · '+time,input:record.input,id:record.id};
        });
        for (const session of raw) {
            const label = !byName.get(session.name) ? session.name+' · '+session.folder_label
                : session.name+(savedLabels.has(session.name) ? ' · 구간 선택' : '');
            importEntries.push({kind:'session',value:'session:'+session.id,group:sessionGroup(session),
                label,input:inputMode,id:session.id});
        }
        const groups = new Map(importEntries.map(entry => [entry.group.key,entry.group.label]));
        const sorted = [...groups].sort((a,b) => a[1].localeCompare(b[1],'ko',{numeric:true}));
        const folders = $('session-folder');
        folders.replaceChildren(new Option('전체 기록',''),...sorted.map(([key,label]) => new Option(label,key)));
        const remembered = localStorage.getItem(importFolderKey());
        folders.value = groups.has(remembered) ? remembered : '';
        $('start').value = $('start').defaultValue;
        $('end').value = $('end').defaultValue;
        $('import-expert-name').value = '';
        updateImportOptions();
        $('import').showModal();
    } catch (err) { setStatus(err.message,true); }
}));
$('close-import').addEventListener('click', () => $('import').close());
$('session-folder').addEventListener('change', () => {
    localStorage.setItem(importFolderKey(),$('session-folder').value);
    updateImportOptions();
});
$('session').addEventListener('change', updateImportEntry);
$('list-session-folder').addEventListener('change', updateListSessionOptions);
$('open-lists').addEventListener('click', async () => {
    const requested = mode;
    try {
        const [lists, sessions] = await Promise.all([api('/api/lists?mode='+mode),api('/api/sessions?mode='+mode)]);
        if (requested !== mode || $('lists').open) return;
        savedLists = lists;
        listSessions = new Map(sessions.map(session => [session.id,session]));
        showListSessionFolders(sessions);
        $('list-start').value = $('list-start').defaultValue;
        $('list-end').value = $('list-end').defaultValue;
        showSavedLists(state.active_list?.id || '');
        $('lists').showModal();
    } catch (err) { setStatus(err.message,true); }
});
$('close-lists').addEventListener('click', () => $('lists').close());
$('list-picker').addEventListener('change', event => editList(event.target.value));
$('list-name').addEventListener('input', () => {
    listDraft.dirty = true;
    $('list-status').textContent = '';
    updateListButtons();
});
$('list-add').addEventListener('click', () => {
    const session = $('list-session').value;
    const start = $('list-start').valueAsNumber, end = $('list-end').valueAsNumber;
    if (!session || !Number.isFinite(start) || !Number.isFinite(end) || start<0 || end>600 || end-start<1 || end-start>25) {
        $('list-status').textContent = '세션을 선택하고 1~25초 길이의 구간을 입력하세요.';
        return;
    }
    listDraft.entries.push({session,start,end});
    listDraft.dirty = true;
    $('list-status').textContent = '';
    showListEntries();
});
$('list-form').addEventListener('submit', async event => {
    event.preventDefault();
    if ($('list-save').disabled) return;
    const body = {mode,name:$('list-name').value.trim(),entries:listDraft.entries};
    if (listDraft.id) body.list_id = listDraft.id;
    listSaving = true;
    $('lists').inert = true;
    updateListButtons();
    try {
        const saved = await api('/api/save-list',body);
        savedLists = [saved,...savedLists.filter(item => item.id !== saved.id)];
        showSavedLists(saved.id);
        $('list-status').textContent = '리스트를 저장했습니다.';
    } catch (err) {
        $('list-status').textContent = err.message;
    } finally {
        $('lists').inert = false;
        listSaving = false;
        updateListButtons();
    }
});
$('list-load').addEventListener('click', () => {
    $('lists').close();
    loadListItem(listDraft.id,0);
});
for (const [button, offset] of [['list-previous',-1],['list-next',1]]) {
    $(button).addEventListener('click', () => {
        const active = state.active_list;
        if (active) loadListItem(active.id,active.index+offset);
    });
}
$('import-form').addEventListener('submit', async event => {
    event.preventDefault();
    const entry = importEntries.find(item => item.value === $('session').value);
    if (!entry) return;
    $('import').close();
    localStorage.setItem(importFolderKey(),$('session-folder').value);
    if (entry.kind === 'session') {
        const body = {mode,role:importRole,source:'session',name:entry.id,
            start:Number($('start').value),end:Number($('end').value)};
        if (importRole === 'expert') body.save_name = $('import-expert-name').value.trim();
        await launch(body);
        return;
    }
    const previous = mode;
    mode = entry.input;
    jobMode = mode;
    busy = true; buttons(); stopPlayback();
    try {
        await api('/api/select-'+importRole, {mode,recording_id:entry.id});
    } catch (err) {
        mode = previous;
        busy = false; buttons(); setStatus(err.message,true);
    }
});
$('settings').addEventListener('click', event => {
    if (!event.ctrlKey && !event.metaKey && !event.shiftKey) {
        event.preventDefault();
        window.open('/settings','motion-settings','popup,width=740,height=760');
    }
});
$('cancel').addEventListener('click', async () => {
    $('cancel').disabled = true;
    try { await api('/api/stop',{}); } catch (err) { setStatus(err.message,true); }
});
$('collect-connect').addEventListener('click', async () => {
    jobMode = 'collect';
    busy = true;
    renderCollection({phase:'checking',missing_nodes:null,session:null});
    buttons();
    setStatus('');
    try {
        await api('/api/collect/connect',{});
    } catch (err) {
        busy = false;
        buttons();
        renderCollection({phase:'failed',missing_nodes:null,session:null});
        setStatus(err.message,true);
    }
});
$('collect-form').addEventListener('submit', async event => {
    event.preventDefault();
    if ($('collect-start').disabled) return;
    $('collect-start').disabled = true;
    try {
        await api('/api/collect',{duration:$('collect-duration').valueAsNumber});
    } catch (err) {
        buttons();
        setStatus(err.message,true);
    }
});
$('collect-stop').addEventListener('click', async () => {
    collectionStopping = true;
    buttons();
    try { await api('/api/stop',{}); } catch (err) {
        collectionStopping = false;
        buttons();
        setStatus(err.message,true);
    }
});
$('scrub').addEventListener('input', event => { stopPlayback(); seek(Number(event.target.value)); });
$('match-playback').addEventListener('click', () => setMatchedPlayback(!matchedPlayback));
$('play').addEventListener('click', () => {
    if (playbackFrame === null) startPlayback();
    else stopPlayback();
});
$('playback-rate').addEventListener('change', event => {
    const rate = Number(event.target.value);
    if (playbackFrame !== null) {
        const now = performance.now();
        beginTime = now - Math.max(0,now-beginTime)*playbackRate/rate;
    }
    playbackRate = rate;
});
const observer = new ResizeObserver(draw);
observer.observe($('pose-canvas'));
poll();
