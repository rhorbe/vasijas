const notice = document.querySelector('#notice');
const fallback = document.querySelector('dialog');
const address = document.querySelector('#url');
let timeout;
for (const link of document.querySelectorAll('nav a')) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'copy';
  button.title = 'Copiar enlace';
  button.setAttribute('aria-label', 'Copiar enlace de ' + (link.querySelector('.format') ? 'la tesina en PDF' : link.textContent.trim()));
  button.innerHTML = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#copy"/></svg>';
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(link.href);
    } catch {
      address.value = link.href;
      fallback.showModal();
      address.select();
      return;
    }
    clearTimeout(timeout);
    document.querySelectorAll('.copy use').forEach(icon => icon.setAttribute('href','#copy'));
    const icon = button.querySelector('use');
    icon.setAttribute('href','#check');
    notice.textContent = 'Enlace copiado';
    timeout = setTimeout(() => {
      notice.textContent = '';
      icon.setAttribute('href','#copy');
    },1800);
  });
  link.after(button);
}
