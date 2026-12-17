const asset = (name) => `assets/${name}.webp`;
const select = (group, current) => {
  group.querySelectorAll('button').forEach((button) => {
    button.setAttribute('aria-pressed', String(button === current));
  });
};
const cards = [
  ["variety-b117", "СВЕЧИ", "Вывески", "Надпись «ЦВЕТЫ»", "variety-b117-before"],
  ["variety-b223", "Аптека", "Вывески", "Надпись «Клиника»", "variety-b223-before"],
  ["variety-b447", "ароматы и уход", "Вывески", "Надпись «парфюмерия-косметика»", "variety-b447-before"],
  ["variety-b532", "ЛИНЗЫ", "Вывески", "Надпись «ОЧКИ»", "variety-b532-before"],
  ["variety-b470", "КОНДИТЕРСКАЯ", "Вывески", "Надпись «ПЕКАРНЯ»", "variety-b470-before"],
  ["variety-b322", "Тихая", "Вывески", "Надпись «Зеленая»", "variety-b322-before"],
  ["variety-b506", "РЕМОНТ", "Вывески", "Надпись «АТЕЛЬЕ»", "variety-b506-before"],
  ["variety-b126", "С СОБОЙ", "Вывески", "Надпись «ССОБОЙ»", "variety-b126-before"],
  ["variety-b756", "ЛЕСНЫЕ", "Этикетки", "Надпись «ТАЕЖНЫЕ»", "variety-b756-before"],
  ["variety-b807", "МИНДАЛЬНАЯ", "Этикетки", "Надпись «АРАХИСОВАЯ»", "variety-b807-before"],
  ["gallery-kvass", "МОРС", "Этикетки", "Слово «КВАС» на банке", "gallery-kvass-before"],
  ["gallery-sugar", "САХАРОК", "Этикетки", "Слово «САХАР» на пакете", "gallery-sugar-before"],
  ["variety-b778", "СЛИВОЧНОЕ", "Этикетки", "Надпись «СЛАДКОСЛИВОЧНОЕ»", "variety-b778-before"],
  ["borsch-after", "БОРЩ ДОМАШНИЙ", "Этикетки", "Надпись на бутылке", "borsch-before"],
  ["variety-b406", "Малина", "Транспорт", "Надпись «Клюква»", "variety-b406-before"],
  ["taxi_domoy", "ДОМОЙ", "Транспорт", "Слово «Такси» на двери", "taxi_domoy-before"],
  ["gallery-bus", "ВОКЗАЛ", "Транспорт", "Указатель «ПАРК» на автобусе", "gallery-bus-before", true],
  ["gallery-van", "ДОСТАВКА", "Транспорт", "Слово «ПОЧТА» на борту фургона", "gallery-van-before", true],
  ["variety-b760", "ГВАРДЕЙЦА", "Обложки", "Надпись «МУШКЕТЕРА»", "variety-b760-before"],
  ["variety-b793", "ЛАЗУРНОГО", "Обложки", "Надпись «ИЗУМРУДНОГО»", "variety-b793-before"],
  ["variety-b802", "АСТРА", "Обложки", "Надпись «ТЕРРА»", "variety-b802-before"],
  ["variety-b822", "ЛЕТНИЙ", "Обложки", "Надпись «ДЕТСКИЙ»", "variety-b822-before"],
  ["variety-b784", "МОРО", "Обложки", "Надпись «МОЭМ»", "variety-b784-before"],
  ["sails_rom", "НАЛИТЬ РОМУ!", "Обложки", "Заголовок книги", "sails_rom-before"],
];
const gallery = document.querySelector('#gallery');
const viewer = document.querySelector('#viewer');
const viewerImage = document.querySelector('#viewer-img');
const viewerOriginal = document.querySelector('#viewer-original');
const viewerTitle = document.querySelector('#viewer-title');
const renderGallery = (category) => {
  gallery.replaceChildren();
  cards.filter(([, , group]) => !category || group === category).forEach(([name, title, , region, original, generated]) => {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'tile';
    card.setAttribute('aria-label', `Увеличить пример «${title}»`);
    const pictures = document.createElement('span');
    pictures.className = 'tile-pair';
    const originalAlt = `${region}. Исходное фото`;
    const resultAlt = `${region}. Результат редактирования «${title}»`;
    [[original, 'До', originalAlt], [name, 'После', resultAlt]].forEach(([file, caption, alt]) => {
      const picture = document.createElement('span');
      picture.className = 'tile-image';
      const image = document.createElement('img');
      image.src = asset(file);
      image.alt = alt;
      image.loading = 'lazy';
      const label = document.createElement('span');
      label.className = 'tile-stage';
      label.textContent = caption;
      picture.append(image, label);
      pictures.append(picture);
    });
    const copy = document.createElement('span');
    copy.className = 'tile-copy';
    const heading = document.createElement('strong');
    heading.textContent = `«${title}»`;
    const label = document.createElement('small');
    label.textContent = generated ? `${region} · Сгенерированный исходник` : region;
    copy.append(label, heading);
    card.append(pictures, copy);
    card.addEventListener('click', () => {
      const originalImage = viewerOriginal.querySelector('img');
      originalImage.src = asset(original);
      originalImage.alt = originalAlt;
      viewerImage.src = asset(name);
      viewerImage.alt = resultAlt;
      viewerTitle.textContent = `${label.textContent} → «${title}»`;
      viewer.showModal();
    });
    gallery.append(card);
  });
};
viewer.addEventListener('click', (event) => {
  if (event.target === viewer) viewer.close();
});
const addChoice = (group, label, active, change) => {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = label;
  button.setAttribute('aria-pressed', String(active));
  button.addEventListener('click', () => {
    select(group, button);
    change();
  });
  group.append(button);
};
const filters = document.querySelector('#filters');
addChoice(filters, 'Все', true, () => renderGallery());
['Транспорт', 'Обложки', 'Этикетки', 'Вывески'].forEach((name) => {
  addChoice(filters, name, false, () => renderGallery(name));
});
renderGallery();

const scenes = [
  ['neon', 'Розовый неон', 'ЦВЕТЫ', ['01', 'ИСКРА'], ['04', 'ВЕСНА']],
  ['neon-rain', 'Кинотеатр', 'КИНО', ['03', 'ЭКРАН'], ['05', 'СЕАНС']],
  ['neon-diner', 'Мокрое стекло', 'НОЧЬ', ['03', 'МЯТА'], ['05', 'РАССВЕТ']],
  ['ornament', 'Ёлочный шар', 'ЗИМА', ['03', 'ЁЛКА'], ['05', 'С НОВЫМ ГОДОМ!']],
  ['can', 'Банка во льду', 'ЛИМОН', ['01', 'ЛАЙМ'], ['04', 'ИМБИРЬ']],
  ['poster', 'Уличная афиша', 'КИНО / В ПАРКЕ', ['01', 'РОК / НА КРЫШЕ'], ['05', 'РИТМ / ГОРОДА']],
];
// Text regions in normalized image coordinates.
const textRegions = {
  neon: [[0.10, 0.32, 0.95, 0.59]],
  'neon-rain': [[0.23, 0.23, 0.80, 0.37]],
  'neon-diner': [[0.18, 0.29, 0.84, 0.51]],
  ornament: [[0.12, 0.41, 0.88, 0.68]],
  can: [[0.25, 0.39, 0.74, 0.61]],
  poster: [[0.095, 0.19, 0.91, 0.56], [0.095, 0.58, 0.91, 0.84]],
};
const sceneButtons = document.querySelector('#scene-pills');
const textButtons = document.querySelector('#text-pills');
const sceneTitle = document.querySelector('#scene-title');
const originalFrame = document.querySelector('#scene-original');
const originalText = document.querySelector('#original-text');
const resultFrame = document.querySelector('#scene-result');
const resultText = document.querySelector('#result-text');
const noise = document.querySelector('#scene-noise');
const noiseContext = noise.getContext('2d');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
let transition = null;
let request = 0;

const setFrame = (image, file, title, text) => {
  image.src = file;
  image.alt = `${title} с надписью «${text}»`;
};

const renderResult = (file, title, text) => {
  setFrame(resultFrame, file, title, text);
  resultText.textContent = text;
};

const paintNoise = (regions) => {
  const density = window.devicePixelRatio || 1;
  const width = Math.max(512, Math.round(resultFrame.clientWidth * density));
  const height = Math.max(512, Math.round(resultFrame.clientHeight * density));
  if (noise.width !== width || noise.height !== height) {
    noise.width = width;
    noise.height = height;
  }
  const feather = Math.max(1, Math.min(width, height) * 0.015);
  const pixels = noiseContext.createImageData(width, height);
  for (const [left, top, right, bottom] of regions) {
    const x0 = Math.floor(left * width);
    const y0 = Math.floor(top * height);
    const x1 = Math.ceil(right * width);
    const y1 = Math.ceil(bottom * height);
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const offset = (y * width + x) * 4;
        const tone = Math.random() * 255;
        const edge = Math.min(x - x0, x1 - x - 1, y - y0, y1 - y - 1);
        pixels.data[offset] = tone;
        pixels.data[offset + 1] = tone;
        pixels.data[offset + 2] = tone;
        pixels.data[offset + 3] = 255 * Math.min(edge / feather, 1);
      }
    }
  }
  noiseContext.putImageData(pixels, 0, 0);
};

const cancelTransition = () => {
  request += 1;
  transition?.cancel();
  transition = null;
};

const animateResult = async (scene, title, variant, text) => {
  cancelTransition();
  const current = request;
  const file = asset(`feature-${scene}-${variant}`);
  const preload = new Image();
  preload.src = file;
  try {
    await preload.decode();
  } catch {
    // Let the image element handle decoding if decode() is unavailable.
  }
  if (current !== request) return;
  if (reducedMotion.matches || !noiseContext || !noise.animate) {
    renderResult(file, title, text);
    return;
  }

  const regions = textRegions[scene];
  paintNoise(regions);
  try {
    const build = noise.animate([{ opacity: 0 }, { opacity: 0.96 }], {
      duration: 230, easing: 'ease-in', fill: 'forwards',
    });
    transition = build;
    await build.finished;
    if (current !== request) return;

    renderResult(file, title, text);
    paintNoise(regions);
    transition = noise.animate([{ opacity: 0.96 }, { opacity: 0 }], {
      duration: 380, easing: 'ease-out',
    });
    build.cancel();
    await transition.finished;
  } catch {
    // A newer choice can interrupt either phase.
  } finally {
    if (current === request) transition = null;
  }
};

const showScene = ([scene, title, before, ...results]) => {
  cancelTransition();
  sceneTitle.textContent = title;
  setFrame(originalFrame, asset(`feature-${scene}-before`), title, before);
  originalText.textContent = before;
  const [first, text] = results[0];
  renderResult(asset(`feature-${scene}-${first}`), title, text);
  textButtons.replaceChildren();
  results.forEach(([variant, text], index) => {
    addChoice(textButtons, text, index === 0, () => {
      animateResult(scene, title, variant, text);
    });
  });
};
scenes.forEach((scene, index) => {
  addChoice(sceneButtons, scene[1], index === 0, () => showScene(scene));
});
showScene(scenes[0]);

const models = [
  ['Вписано', 0.849, 0.958, 0.018, 6.420],
  ['FLUX.2 без LoRA', 0.744, 0.890, 0.062, 15.070],
  ['FLUX.3 без LoRA', 0.527, 0.652, 0.053, 11.650],
  ['Kandinsky 5.0 I2I Lite SFT', 0.416, 0.670, 0.098, 17.370],
  ['FLUX-Text (оригинал)', 0.271, 0.714, 0.022, 6.340],
  ['Qwen-Image-Edit', 0.035, 0.136, 0.073, 22.360],
];
const metrics = [
  ['Sen.ACC', 'Доля рамок, где OCR прочитал всю строку без ошибок. Больше — лучше.', 1, 3],
  ['NED', 'Средняя близость распознанной строки к целевой по расстоянию редактирования. Больше — лучше.', 1, 3],
  ['LPIPS', 'Воспринимаемое различие между результатом и исходной фотографией. Меньше — лучше.', 0.1, 3],
  ['FID', 'Расстояние между распределениями сгенерированных и исходных изображений. Меньше — лучше.', 25, 3],
];
const chart = document.querySelector('#chart');
const metricDescription = document.querySelector('#metric-description');
const renderMetric = (index) => {
  const [, description, max, precision] = metrics[index];
  const valueAt = index + 1;
  const direction = index < 2 ? -1 : 1;
  const format = new Intl.NumberFormat('en-US', {
    style: 'decimal',
    minimumFractionDigits: precision,
    maximumFractionDigits: precision,
  });
  metricDescription.textContent = description;
  chart.replaceChildren();
  [...models].sort((a, b) => direction * (a[valueAt] - b[valueAt])).forEach((model) => {
    const row = document.createElement('div');
    row.className = model === models[0] ? 'bar-row featured' : 'bar-row';
    const label = document.createElement('span');
    label.textContent = model[0];
    const track = document.createElement('div');
    track.className = 'track';
    track.setAttribute('aria-hidden', 'true');
    const fill = document.createElement('div');
    fill.className = 'fill';
    fill.style.width = `${100 * model[valueAt] / max}%`;
    track.append(fill);
    const value = document.createElement('strong');
    value.textContent = format.format(model[valueAt]);
    row.append(label, track, value);
    chart.append(row);
  });
};
const metricButtons = document.querySelector('#metrics');
metrics.forEach(([label], index) => {
  addChoice(metricButtons, label, index === 0, () => renderMetric(index));
});
renderMetric(0);
