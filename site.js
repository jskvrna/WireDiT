document.querySelectorAll('[data-lang]').forEach(link => {
  link.addEventListener('click', () => { link.hash = location.hash; });
});
const copy = document.getElementById('copy');
const feedback = document.getElementById('copy-feedback');
let feedbackTimer;
copy.addEventListener('click', async () => {
  const bib = document.getElementById('bib');
  try {
    await navigator.clipboard.writeText(bib.textContent);
    feedback.textContent = copy.dataset.ok;
  } catch {
    const range = document.createRange();
    range.selectNodeContents(bib);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    feedback.textContent = copy.dataset.fail;
  }
  clearTimeout(feedbackTimer);
  feedbackTimer = setTimeout(() => { feedback.textContent = ''; }, 2500);
});

const walkthroughFrame = document.querySelector('#walkthrough .walkthrough-frame');
const walkSteps = document.querySelectorAll('#walkthrough .walk-steps li[data-step]');
if (walkthroughFrame) {
  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let frameVisible = false;

  const postToWalkthrough = (msg) => {
    if (walkthroughFrame.contentWindow) {
      walkthroughFrame.contentWindow.postMessage(msg, '*');
    }
  };

  const setActiveStep = (stepNum) => {
    walkSteps.forEach((li) => {
      li.classList.toggle('is-active', Number(li.dataset.step) === stepNum);
    });
  };

  walkSteps.forEach((li) => {
    const trigger = () => {
      const stepNum = Number(li.dataset.step);
      setActiveStep(stepNum);
      postToWalkthrough({ type: 'wt-jump-step', step: stepNum });
    };
    li.addEventListener('click', trigger);
    li.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        trigger();
      }
    });
  });

  window.addEventListener('message', (e) => {
    if (e.source !== walkthroughFrame.contentWindow) return;
    const msg = e.data;
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'wt-step') {
      setActiveStep(Number(msg.step));
    } else if (msg.type === 'wt-ready' && frameVisible && !reducedMotion) {
      postToWalkthrough({ type: 'wt-visible', visible: true });
    }
  });

  if ('IntersectionObserver' in window && !reducedMotion) {
    const observer = new IntersectionObserver((entries) => {
      frameVisible = entries[0].isIntersecting;
      postToWalkthrough({ type: 'wt-visible', visible: frameVisible });
    }, { threshold: 0.3 });
    observer.observe(walkthroughFrame);
  }
}

const mainViewerFrame = document.querySelector('#reconstruction .viewer-frame');
if (mainViewerFrame && 'IntersectionObserver' in window) {
  const mainObserver = new IntersectionObserver((entries) => {
    if (mainViewerFrame.contentWindow) {
      mainViewerFrame.contentWindow.postMessage({ type: 'viewer-visible', visible: entries[0].isIntersecting }, '*');
    }
  }, { threshold: 0.05 });
  mainObserver.observe(mainViewerFrame);
}

const teaser = document.querySelector('.teaser');
if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
  new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) teaser.play().catch(() => {}); // the browser may block autoplay; the controls still work
    else teaser.pause();
  }, { threshold: 0.4 }).observe(teaser);
}
