const asset = (name) => `assets/${name}.webp`;
const select = (group, current) => {
  group.querySelectorAll('button').forEach((button) => {
    button.setAttribute('aria-pressed', String(button === current));
  });
};
const cards = [
  ['taxi_domoy', 'ДОМОЙ', 'Транспорт', 'Слово «Такси» на двери', 'taxi_domoy-before'],
  ['atlas_metro', 'КАРТА МЕТРО', 'Обложки', 'Заголовок атласа', 'atlas_metro-before'],
  ['sails_rom', 'НАЛИТЬ РОМУ!', 'Обложки', 'Заголовок книги', 'sails_rom-before'],
  ['atlas_pivo', 'АТЛАС ПИВА', 'Обложки', 'Заголовок атласа', 'atlas_pivo-before'],
  ['borsch-after', 'БОРЩ ДОМАШНИЙ', 'Этикетки', 'Надпись на бутылке', 'borsch-before'],
  ['dentist_neboites', 'НЕ БОЙТЕСЬ', 'Вывески', 'Крупная строка на табличке', 'dentist_neboites-before'],
  ['cola-after', 'КОЛА ХОЛОДНАЯ', 'Этикетки', 'Надпись на бутылке', 'cola-before'],
  ['taxi_syuda', 'СЮДА', 'Транспорт', 'Слово «Такси» на двери', 'taxi_syuda-before'],
  ['strugatskie_grimm', 'БРАТЬЯ ГРИММ', 'Обложки', 'Имена авторов на обложке', 'strugatskie_grimm-before'],
  ['dentist_otkryto', 'ОТКРЫТО ВСЕГДА', 'Вывески', 'Крупная строка на табличке', 'dentist_otkryto-before'],
];
const gallery = document.querySelector('#gallery');
const viewer = document.querySelector('#viewer');
const viewerImage = document.querySelector('#viewer-img');
const viewerOriginal = document.querySelector('#viewer-original');
const viewerTitle = document.querySelector('#viewer-title');
const renderGallery = (category) => {
  gallery.replaceChildren();
  cards.filter(([, , group]) => !category || group === category).forEach(([name, title, , region, original]) => {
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
    label.textContent = region;
    copy.append(label, heading);
    card.append(pictures, copy);
    card.addEventListener('click', () => {
      const originalImage = viewerOriginal.querySelector('img');
      originalImage.src = asset(original);
      originalImage.alt = originalAlt;
      viewerImage.src = asset(name);
      viewerImage.alt = resultAlt;
      viewerTitle.textContent = `${region} → «${title}»`;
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
const sceneButtons = document.querySelector('#scene-pills');
const frameButtons = document.querySelector('#frame-pills');
const sceneTitle = document.querySelector('#scene-title');
const frameGrid = document.querySelector('#scene-frames');
const frames = [...frameGrid.querySelectorAll('.scene-frame')];
const frameLabels = ['Исходник', 'Вариант 1', 'Вариант 2'];
frameLabels.forEach((label, index) => {
  addChoice(frameButtons, label, index === 1, () => {
    frameGrid.dataset.frame = index;
  });
});
scenes.forEach(([scene, title, originalText, ...results], index) => {
  addChoice(sceneButtons, title, index === 0, () => {
    sceneTitle.textContent = title;
    [['before', originalText], ...results].forEach(([variant, text], frameIndex) => {
      const frame = frames[frameIndex];
      const image = frame.querySelector('img');
      image.src = asset(`feature-${scene}-${variant}`);
      image.alt = `${title} с надписью «${text}»`;
      frame.querySelector('strong').textContent = text;
    });
  });
});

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
