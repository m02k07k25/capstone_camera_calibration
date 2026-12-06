'use strict';
const $ = (id) => document.getElementById(id);
const roles = ['expert', 'user'];
const jointLabels = ['어깨', '팔꿈치', '손목'];
const edges = [[0,1],[1,2],[3,4],[4,5],[0,3],[0,6],[3,7],[6,7],[8,0],[8,3]];
const emptyPose = [[-.47,-1], [-.57,-.55], [-.62,-.14], [.47,-1], [.57,-.55],
    [.62,-.14], [-.29,0], [.29,0], [0,-1.38]];
const modes = {
    imu: ['IMU 8개 · 카메라 없이 기록', '3D 자세 추정'],
    mono: ['카메라 1대 · 같은 위치와 방향에서 촬영', '화면상의 2D 각도'],
    stereo: ['카메라 2대 · 스테레오 보정 필요', '3D 관절 각도'],
};
let mode = 'imu', state = {clips:{}}, activeJoint = null;
let busy = false, revision = -1, importRole = null, playbackFrame = null, beginTime;
let sessionFolders = new Map();
let feedbackArms = [];
let playbackRate = Number($('playback-rate').value);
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

function buttons() {
    document.querySelectorAll('[data-mode]').forEach((button) => {
        button.disabled = busy;
        button.setAttribute('aria-pressed',String(button.dataset.mode === mode));
    });
    document.querySelectorAll('.record').forEach((button) => {
        const role = button.dataset.live || button.dataset.import;
        button.disabled = busy || (role === 'user' && !state.clips.expert);
    });
    $('expert-library').disabled = busy;
    $('play').disabled = $('scrub').disabled = $('playback-rate').disabled = busy || !state.clips.expert;
    const active = state.active_list;
    $('active-list').hidden = !active;
    $('active-list-label').textContent = active ? active.name+' · '+(active.index+1)+'/'+active.count : '';
    $('list-previous').disabled = busy || !active || active.index === 0;
    $('list-next').disabled = busy || !active || active.index+1 >= active.count;
}

function draw(role) {
    const canvas = $(role+'-canvas');
    const rect = canvas.getBoundingClientRect();
    const dpi = window.devicePixelRatio || 1;
    const width = rect.width, height = rect.height;
    if (canvas.width !== Math.round(width*dpi) || canvas.height !== Math.round(height*dpi)) {
        canvas.width = Math.round(width*dpi);
        canvas.height = Math.round(height*dpi);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpi,0,0,dpi,0,0);
    ctx.clearRect(0,0,width,height);
    const clip = state.clips[role], index = Number($('scrub').value);
    const frame = clip ? clip.frames[index] : emptyPose;
    const scale = Math.min(height*.37,width*.21);
    const p = frame.map(point => point && [width*.5+point[0]*scale,height*.69+point[1]*scale]);
    const color = clip ? (role==='expert' ? '#168579' : '#4668ba') : '#bfccd9';
    const highlighted = activeJoint;
    ctx.lineWidth = clip ? 4 : 3;
    ctx.lineCap = 'round';
    ctx.strokeStyle = color;
    for (const [a,b] of edges) {
        if (!p[a] || !p[b]) continue;
        ctx.beginPath(); ctx.moveTo(...p[a]); ctx.lineTo(...p[b]); ctx.stroke();
    }
    p.forEach((point,i) => {
        if (!point) return;
        ctx.beginPath(); ctx.arc(...point,i===highlighted ? 7 : (i===8 ? 7 : 4),0,2*Math.PI);
        ctx.fillStyle = i===highlighted ? '#d15c37' : color; ctx.fill();
        if (i===highlighted) {
            ctx.beginPath(); ctx.arc(...point,10,0,2*Math.PI); ctx.lineWidth=1.5;
            ctx.strokeStyle='#d15c37'; ctx.stroke();
        }
    });
    const placeholder = $(role+'-empty');
    const interpolated = Boolean(clip?.interpolated_frames?.[index]);
    placeholder.classList.toggle('gap-note', interpolated);
    placeholder.hidden = !$(role+'-preview').hidden || Boolean(clip && frame.some(Boolean) && !interpolated);
    placeholder.textContent = interpolated ? 'IMU 누락 · 보간 표시' : clip ? '이 구간의 자세를 측정하지 못했습니다.' :
        (role==='expert' ? '전문가 동작을 기록하세요.' : '전문가 동작을 따라 기록하세요.');
}

function seek(value) {
    $('scrub').value = value;
    $('progress').textContent = Math.round(value/120*100)+'%';
    roles.forEach(draw);
    renderArmFeedback(value);
}

function node(tag, content, className) {
    const child = document.createElement(tag);
    child.textContent = content;
    if (className) child.className = className;
    return child;
}

function drawArmCue(panel, cues) {
    const {canvas, side} = panel;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(2,0,0,2,0,0);
    ctx.clearRect(0,0,canvas.width/2,canvas.height/2);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const joints = [[52,17],[52+side*9,50],[52+side*13,86]];
    ctx.strokeStyle = '#74869e';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(...joints[0]);
    joints.slice(1).forEach(point => ctx.lineTo(...point));
    ctx.stroke();
    joints.forEach(([x,y], index) => {
        const selected = panel.joints[index].row.landmark === activeJoint;
        const cue = cues[index];
        ctx.fillStyle = selected ? '#d15c37' : cue ? '#05776a' : '#a6b3c2';
        ctx.beginPath();
        ctx.arc(x,y,selected ? 6 : 4,0,2*Math.PI);
        ctx.fill();
        if (cue && cue.direction !== 'hold') drawCorrection(ctx, x, y, side, cue.direction);
    });
}

function drawCorrection(ctx, x, y, side, direction) {
    const elbow = direction==='bend' || direction==='extend';
    let tail, head, control;
    if (elbow) {
        tail = [x+side*13,y+17];
        head = [x+side*27,y-9];
        control = [x+side*31,y+17];
        if (direction==='extend') [tail,head] = [head,tail];
    } else {
        const vectors = {left:[-1,0],right:[1,0],up:[0,-1],down:[0,1],
            forward:[side*.7,-.7],back:[-side*.7,.7]};
        const [dx,dy] = vectors[direction];
        const centerX = x+side*19;
        tail = [centerX-dx*10,y-dy*10];
        head = [centerX+dx*10,y+dy*10];
        control = tail;
    }
    ctx.strokeStyle = '#05776a';
    ctx.lineWidth = 2.7;
    ctx.beginPath();
    ctx.moveTo(...tail);
    ctx.quadraticCurveTo(...control,...head);
    ctx.stroke();
    const angle = Math.atan2(head[1]-control[1],head[0]-control[0]);
    ctx.beginPath();
    ctx.moveTo(head[0]-7*Math.cos(angle-.48),head[1]-7*Math.sin(angle-.48));
    ctx.lineTo(...head);
    ctx.lineTo(head[0]-7*Math.cos(angle+.48),head[1]-7*Math.sin(angle+.48));
    ctx.stroke();
}

function renderArmFeedback(frame) {
    for (const panel of feedbackArms) {
        const key = frame+'-'+activeJoint;
        if (panel.lastFrame === key) continue;
        panel.lastFrame = key;
        const cues = panel.joints.map(joint => joint.row.cues[frame]);
        drawArmCue(panel, cues);
        panel.joints.forEach(({row, button, instruction}, index) => {
            const text = cues[index]?.instruction || '이 장면의 자세 데이터 없음';
            if (instruction.textContent !== text) instruction.textContent = text;
            button.setAttribute('aria-pressed',String(row.landmark===activeJoint));
        });
    }
}

function feedback() {
    const container = $('feedback');
    container.replaceChildren();
    feedbackArms = [];
    const result = state.result;
    $('feedback-empty').hidden = Boolean(result);
    $('feedback-empty').textContent = state.warning || '두 동작을 기록하면 관절별 차이를 볼 수 있습니다.';
    $('comparison-note').hidden = !result;
    if (!result) return;
    for (const [arm, side] of [['왼팔',-1],['오른팔',1]]) {
        const panel = node('section','','arm-panel');
        panel.append(node('h3',arm));
        const content = node('div','','arm-panel-content');
        const canvas = node('canvas','','arm-cue');
        canvas.width = 208;
        canvas.height = 208;
        canvas.setAttribute('aria-hidden','true');
        const list = node('div','','arm-joints');
        const rows = result.rows.filter(row => (row.landmark < 3) === (side < 0));
        const joints = rows.map(row => {
            const button = node('button','','joint');
            button.type = 'button';
            button.setAttribute('aria-label',row.name);
            button.title = '비교에 사용한 지점 '+row.used_frames+'/'+result.sample_count;
            const instruction = node('span','','cue');
            button.append(node('strong',jointLabels[row.landmark % 3]),instruction);
            button.disabled = row.example_frame === undefined;
            button.addEventListener('click', () => {
                stopPlayback();
                activeJoint = row.landmark;
                seek(row.example_frame);
            });
            list.append(button);
            return {row, button, instruction};
        });
        content.append(canvas,list);
        panel.append(content);
        container.append(panel);
        feedbackArms.push({canvas,side,joints});
    }
    renderArmFeedback(Number($('scrub').value));
}

function stopPlayback() {
    if (playbackFrame !== null) cancelAnimationFrame(playbackFrame);
    playbackFrame = null;
    $('play').textContent = '▶ 재생';
    $('play').setAttribute('aria-label','동작 재생');
}

function updateSessionOptions(prefix = '') {
    const folder = sessionFolders.get($(prefix+'session-folder').value);
    const session = $(prefix+'session');
    session.replaceChildren(...(folder?.entries || []).map(entry => new Option(entry.name, entry.id)));
    if (!folder) session.add(new Option('사용 가능한 세션 없음', ''));
    session.disabled = $(prefix ? 'list-add' : 'import-submit').disabled = !folder;
}

function showSessionFolders(entries, prefix = '') {
    const folders = $(prefix+'session-folder');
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
    updateSessionOptions(prefix);
}

function playbackDurationMs() {
    return state.clips.expert.duration_s*1000/playbackRate;
}

function play(timestamp) {
    const duration = playbackDurationMs();
    const progress = (Math.max(0,timestamp-beginTime)%duration)/duration;
    seek(Math.round(progress*120));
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
    roles.forEach(role => {
        const clip = state.clips[role];
        const info = $(role+'-info');
        info.textContent = clip ? [clip.saved_name, clip.duration_s.toFixed(1)+'초 구간'].filter(Boolean).join(' · ') :
            (role==='expert' ? '기준 동작' : '따라 한 동작');
        info.title = clip?.saved_name || '';
    });
    activeJoint = null;
    stopPlayback(); seek(0); feedback(); buttons();
    if (autoplay && !busy) startPlayback();
}

function showExpertLibrary(recordings) {
    const library = $('expert-library');
    const placeholder = new Option('기록 선택', '');
    placeholder.disabled = true;
    library.replaceChildren(placeholder, ...recordings.map(recording => {
        const time = new Date(recording.saved_at*1000).toLocaleString();
        return new Option(recording.name+' · '+time, recording.id);
    }));
    library.value = '';
    $('expert-library-field').hidden = !recordings.length;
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
        if (job.running && !busy) stopPlayback();
        busy = job.running;
        buttons();
        roles.forEach(role => {
            const image = $(role+'-preview');
            const newImage = busy && job.mode===mode && job.role===role && job.preview;
            if (newImage) {
                image.src = 'data:image/jpeg;base64,'+job.preview;
                image.hidden = false;
                $(role+'-empty').hidden = true;
            } else if (!image.hidden) {
                image.hidden = true;
                image.removeAttribute('src');
                draw(role);
            }
        });
        if (busy) setStatus(job.message,false,true);
        else if (revision!==job.revision) {
            revision = job.revision;
            setStatus(job.message,Boolean(job.error));
            await refresh(!job.error);
        }
    } catch (err) {
        setStatus(err.message,true);
    } finally {
        window.setTimeout(poll,500);
    }
}

document.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', async () => {
    if (mode===button.dataset.mode) return;
    stopPlayback();
    mode = button.dataset.mode;
    state = {clips:{}};
    buttons();
    $('mode-note').textContent = modes[mode][0];
    $('mode-measure').textContent = modes[mode][1];
    setStatus('');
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
document.querySelectorAll('[data-import]').forEach(button => button.addEventListener('click', async () => {
    importRole = button.dataset.import;
    try {
        const sessions = await api('/api/sessions?mode='+mode);
        showSessionFolders(sessions);
        const savingExpert = importRole === 'expert';
        $('import-expert-name-label').hidden = !savingExpert;
        $('import-expert-name').disabled = !savingExpert;
        $('import-expert-name').value = '';
        $('import-submit').textContent = savingExpert ? '전문가 기록으로 저장' : '가져오기';
        showExpertLibrary(savingExpert ? state.experts || [] : []);
        $('import').showModal();
    } catch (err) { setStatus(err.message,true); }
}));
$('close-import').addEventListener('click', () => $('import').close());
$('session-folder').addEventListener('change', () => updateSessionOptions());
$('list-session-folder').addEventListener('change', () => updateSessionOptions('list-'));
$('open-lists').addEventListener('click', async () => {
    const requested = mode;
    try {
        const [lists, sessions] = await Promise.all([api('/api/lists?mode='+mode),api('/api/sessions?mode='+mode)]);
        if (requested !== mode || $('lists').open) return;
        savedLists = lists;
        listSessions = new Map(sessions.map(session => [session.id,session]));
        showSessionFolders(sessions,'list-');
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
$('expert-library').addEventListener('change', async (event) => {
    const library = event.target;
    const recording_id = library.value;
    if (!recording_id) return;
    library.value = '';
    $('import').close();
    busy = true; buttons(); stopPlayback();
    try {
        await api('/api/select-expert', { mode, recording_id });
    } catch (err) {
        busy = false; buttons(); setStatus(err.message,true);
    }
});
$('import-form').addEventListener('submit', (event) => {
    event.preventDefault();
    $('import').close();
    const body = {mode,role:importRole,source:'session',name:$('session').value,
        start:Number($('start').value),end:Number($('end').value)};
    if (importRole === 'expert') body.save_name = $('import-expert-name').value.trim();
    launch(body);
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
$('scrub').addEventListener('input', event => { stopPlayback(); seek(Number(event.target.value)); });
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
const observer = new ResizeObserver(() => roles.forEach(draw));
roles.forEach(role => observer.observe($(role+'-canvas')));
poll();
