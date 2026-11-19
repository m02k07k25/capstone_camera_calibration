'use strict';
const form = document.getElementById('settings-form');
const message = document.getElementById('settings-status');
const save = document.getElementById('save');
document.getElementById('close').addEventListener('click', () => {
    if (window.opener) window.close();
    else window.location.href = '/';
});
fetch('/api/settings').then(response => response.json()).then(values => {
    for (const [key,value] of Object.entries(values)) form.elements.namedItem(key).value = value;
    save.disabled = false;
}).catch(error => { message.textContent = error.message; });
form.addEventListener('submit', async (event) => {
    event.preventDefault(); save.disabled = true;
    const settings = {};
    for (const [name,value] of new FormData(form))
        settings[name] = form.elements.namedItem(name).type==='number' ? Number(value) : value.trim();
    try {
        const response = await fetch('/api/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(settings)});
        const result = await response.json();
        message.textContent = response.ok ? '설정을 저장했습니다.' : result.error;
    } catch (error) { message.textContent = error.message; }
    finally { save.disabled = false; }
});
